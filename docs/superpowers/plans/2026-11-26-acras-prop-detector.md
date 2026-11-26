# ACRAS Propeller-Aircraft Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python package that downloads ACRAS flight/sound/weather data in rolling batches, labels every second "propeller aircraft audible / not / unsure" from ADS-B geometry, trains a gradient-boosting baseline and a small CNN, and evaluates them on continuous days with false alarms per hour — plus a `predict()` entry point for IAV.

**Architecture:** One package `src/acras/`, one module per pipeline stage. Stages talk through files under `data/` (Parquet for tables, NPZ for sound and windows), so any stage can be rerun alone. All tunable numbers live in `src/acras/config.py`. A single CLI (`acras <stage>`) runs each stage.

**Tech Stack:** Python 3.12, uv, numpy, pandas, pyarrow, scikit-learn (HistGradientBoosting), PyTorch (CPU / Apple MPS), matplotlib; pytest, pytest-cov, ruff.

**Spec:** `docs/superpowers/specs/2026-11-25-acras-prop-detector-design.md` (read it first; section numbers below refer to it). Throwaway reference code from the data audit: `spikes/` (do not import it).

## Global Constraints

- Python `>=3.12,<3.13`, managed with uv (`uv sync`, `uv run pytest`, `uv run acras ...`).
- Runtime deps only: numpy, pandas, pyarrow, scikit-learn, torch, matplotlib. Dev: pytest, pytest-cov, ruff. Adding one needs team agreement.
- Every tunable number comes from `CFG` in `src/acras/config.py`; no literals for radii, margins, thresholds, dates elsewhere.
- Type hints on every signature; frozen dataclasses for data containers; `logging`, not `print`.
- API key: from env `ACRAS_API_KEY` or `.env`; never printed, logged, put in an exception message, a URL, or a `repr`.
- API: one request at a time per key; on HTTP 429 sleep `Retry-After` then retry; `to` is exclusive; ≤ 1 h per call for flights and sound, ≤ 1 day for meteo.
- All times UTC. Internal time = int64 epoch seconds (`ts`). Sound second = `startTime // 1000`.
- Data lives under `CFG.data_dir()` (default `<repo>/data`, override `ACRAS_DATA_DIR`); nothing under `data/`, `models/`, `results/` is committed; never inside a cloud-synced folder.
- Each person downloads with their own key; data files are never shared (terms of use).
- Never hold more than one hour of raw flight JSON or one sound slot of raw JSON in memory.
- Tests run offline with synthetic data; coverage ≥ 80 % on `src/acras` (`uv run pytest --cov=acras`).
- Report: aggregate tables and curves only; no spectrogram images or noise maps until IAV approves.
- Branch per task (`feat/<task-slug>`), conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), PR into `main`.

## Review Focus

1. **Station outage** — the API returns empty streams for an hour: the download marks it done instead of retrying forever, and windows over missing seconds are invalid (never labelled NONE). Tests: Task 8 `test_empty_slot_marked_done`, Task 13 `test_window_with_gap_is_invalid`.
2. **Interrupted download** (crash or 429 storm mid-day) — rerun resumes and produces no duplicate rows. Test: Task 6 `test_crash_mid_run_then_resume_no_duplicates`.
3. **Airborne aircraft with null altitude or null type** — geometry falls back to horizontal distance and the seconds are UNSURE, never PROP or NONE. Test: Task 10 `test_unknown_type_null_altitude_is_unsure`.
4. **Pass crossing midnight** (day-file boundary) — one pass, and labels just after 00:00 see the aircraft from the previous day's file. Tests: Task 6 `test_pass_across_midnight_single_row`, Task 10 `test_labels_use_previous_day_tracks`.
5. **`predict()` on short or gappy input** (fewer than `window_s` seconds, gaps, a single `/last` record) — returns NaN for unscorable seconds and never raises. Test: Task 16 `test_predict_short_and_gappy_input`.

## File Structure

```
pyproject.toml                      # deps, `acras` console script, pytest/ruff config
src/acras/__init__.py
src/acras/config.py                 # Config, Station, CFG, data_dir(), api_key(), season_of()
src/acras/sound.py                  # SoundBlock: parse API payloads, npz save/load, concat, slice
src/acras/api.py                    # ApiClient (serial, 429), hour_chunks, fetch_* helpers
src/acras/aircraft_types.py         # AircraftClass, classify(), build_type_table()
src/acras/resources/icao_types.csv  # Designator,Description (from ICAO Doc 8643, committed)
src/acras/geometry.py               # station_geometry, speed_of_sound, interpolate_tracks, apparent_geometry
src/acras/flights.py                # reduce_flight_batch, download_flights, load_tracks, build_passes
src/acras/meteo.py                  # reduce_meteo, download_meteo, temperature_at
src/acras/download.py               # SoundSlot, plan_slots, plan_eval_slots, download_slots, load_sound
src/acras/quality.py                # excluded days/hours, completeness, Tannay fault flag, select_days
src/acras/labels.py                 # Label, label_station_day, apply_audibility
src/acras/calibrate.py              # measured_direction, pass_agreement, is_audible, fit_delta
src/acras/background.py             # Features1s, preprocess, NoiseMap, build_noise_map, sweep_mask
src/acras/dataset.py                # WindowArrays, WindowSet, sliding_windows, sampling, groups, folds
src/acras/models/__init__.py        # WindowModel protocol
src/acras/models/features.py        # window_features, FEATURE_NAMES
src/acras/models/baseline.py        # BaselineModel (HistGradientBoosting)
src/acras/models/cnn.py             # CnnModel (PyTorch)
src/acras/models/cv.py              # run_cv, run_transfer, train_final
src/acras/evaluate.py               # events, truth passes, matching, metrics, threshold_for_far
src/acras/detector.py               # ModelBundle, score_sound, predict
src/acras/cli.py                    # argparse subcommands, one per stage
tests/helpers.py                    # synthetic tracks, sound blocks, fake API opener
tests/test_<module>.py              # one test file per module
report/                             # main.tex + figures/ (aggregate only)
```

The spec's `scripts/` folder becomes CLI subcommands in `cli.py` (one entry point, same "one command per stage"). The spec's `download.py` is split into `flights.py`, `meteo.py`, `download.py` (sound) to keep files focused.

**Test helpers:** names in the test snippets that are not listed under a task's *Produces* (e.g. `straight_track`, `synthetic_block`, `FakeClient`, `ST1`, `NOON`, `tiny_study`) are synthetic-data builders and fixtures. Each task adds the ones it needs to `tests/helpers.py` (shared builders) or `tests/conftest.py` (fixtures), with the behaviour the assertions imply.

## Team Schedule

| Dates | Person A | Person B | Person C |
|---|---|---|---|
| Nov 26–29 | Tasks 1, 2, 3, 6, 8 | Tasks 4, 5, 7 | Task 9, then Task 12 on `data/spike/` sound |
| Nov 29–30 night | Task 19 steps 1–2 (everyone downloads overnight with own key) | | |
| Dec 1–7 | Tasks 15, 16, 17 | Tasks 10, 11, then Task 19 steps 3–4 | Tasks 12, 13, 14 |
| Dec 8–12 | Task 18 (with C) | Task 19 step 5, manual checks | Task 18 (with A) |
| Dec 13–17 | Task 20, report | report | report |

Tasks 1–3 must land first (everyone imports `config`, `sound`, `api`). Within a stream, follow task order.

---

## Foundation

### Task 1: Project scaffold and config

**Files:**
- Create: `pyproject.toml`, `src/acras/__init__.py`, `src/acras/config.py`, `src/acras/cli.py`, `tests/test_config.py`, `tests/helpers.py` (with `ts(iso: str) -> int`), `tests/conftest.py`
- Modify: `.gitignore` (add `.venv/`, `.coverage`, `models/`, `results/`, `.pytest_cache/`)

**Interfaces:**
- Produces: `Station(name: str, lat: float, lon: float, alt_m: float)` (frozen), `Config` (frozen dataclass), `CFG: Config`, `data_dir() -> Path`, `api_key() -> str`, `season_of(ts: int) -> Literal["summer", "winter"]`, `main(argv: list[str] | None = None) -> int` in `cli.py` (argparse with subparsers; later tasks add subcommands).

`Config` fields and values (copy exactly):

| Field | Value |
|---|---|
| `api_base` | `"https://acras.iav.ch/api/"` |
| `zone_id` | `"01a0435f-514a-7e54-b78e-51552112e6be"` |
| `stations` | `{"ACRAS1-8": Station("ACRAS1-8", 46.3084315, 6.13360817, 460.8), "ACRAS2-8": Station("ACRAS2-8", 46.307697223, 6.182436939, 390.3532)}` |
| `keep_km` / `core_km` | `15.0` / `3.0` |
| `outer_km` | `{"PROP": 5.0, "HELI": 5.0, "JET": 10.0, "OTHER": 10.0, "UNKNOWN": 10.0}` |
| `ground_outer_km` | `5.0` (any aircraft or vehicle on the ground) |
| `elev_cutoff_deg` / `margin_s` / `pass_gap_s` | `15.0` / `10` / `120` |
| `delay_offset_s` | `{"ACRAS1-8": -2.0, "ACRAS2-8": -1.0}` |
| `default_temp_c` | `10.0` |
| `window_s` | `20` |
| `hum_window_s` / `hum_step_s` / `hum_min_history_s` | `600` / `10` / `60` |
| `lf_band_hz` / `lf_bin_hz` / `vlf_bin_hz` | `(35, 650)` / `5` / `1` |
| `slot_pad_s` / `none_slots_per_day` / `none_slot_s` / `other_slots_per_day` | `90` / `12` / `300` / `8` |
| `train_stride_s` / `neg_pos_ratio` / `n_groups` | `5` / `5` / `5` |
| `max_fa_per_hour` | `1.0` |
| `event_merge_s` / `event_min_s` / `match_tol_s` | `5` / `3` / `10` |
| `audible_az_tol_deg` / `audible_el_tol_deg` / `overhead_elev_deg` / `audible_level_db` / `audible_min_seconds` | `10.0` / `15.0` / `60.0` / `10.0` / `10` |
| `sweep_window_s` / `sweep_min_deg_s` / `sweep_max_deg_s` / `sweep_resid_deg` / `sweep_min_peak` / `noise_density_max` | `20` / `0.3` / `8.0` / `5.0` / `10` / `1e-3` |
| `fault_db` / `fault_hours_utc` | `-95.0` / `(0, 4)` |
| `summer_months` | `(5, 6, 7, 8)` |
| `study_weeks_summer` | `("2025-08-11", "2025-08-18", "2025-08-25", "2026-07-13", "2026-07-20")` (Mondays) |
| `study_weeks_winter` | `("2026-01-12", "2026-01-19", "2026-01-26", "2026-02-02", "2026-02-09")` |
| `eval_days` | `("2025-12-16", "2026-02-21", "2026-07-29", "2026-08-01")` |
| `outage_days` | `{"ACRAS2-8": ranges 2025-10-29..11-06, 2025-11-22..23, 2026-03-01..03-10, 2026-05-08..05-17, 2026-07-08..07-12, 2026-10-02, 2026-11-06..08 (inclusive); "ACRAS1-8": 2025-12-01, 2026-10-01}` stored as tuples of `(first, last)` ISO dates |
| `missing_hours_utc` | `("2025-10-26T01:00:00Z", "2026-10-25T01:00:00Z")` (both stations) |
| `seed` | `0` |
| `cnn_channels` / `cnn_lr` / `cnn_batch` / `cnn_max_epochs` / `cnn_patience` | `(16, 32, 64)` / `1e-3` / `128` / `20` / `3` |

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py`

```python
def test_stations_match_spec():
    s = CFG.stations["ACRAS1-8"]
    assert (s.lat, s.lon, s.alt_m) == (46.3084315, 6.13360817, 460.8)

def test_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert data_dir() == tmp_path

def test_api_key_from_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("ACRAS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("ACRAS_API_KEY=abc123\n")
    assert api_key() == "abc123"

def test_missing_api_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("ACRAS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="ACRAS_API_KEY"):
        api_key()

def test_season_of():
    assert season_of(ts("2026-07-15")) == "summer"
    assert season_of(ts("2026-01-15")) == "winter"
    assert season_of(ts("2025-09-01")) == "winter"

def test_study_and_eval_days_avoid_outages():
    days = all_study_days(CFG) + [date.fromisoformat(d) for d in CFG.eval_days]
    for st in CFG.stations:
        assert not any(in_outage(st, d, CFG) for d in days)

def test_eval_days_not_in_study_weeks():
    assert not set(CFG.eval_days) & {d.isoformat() for d in all_study_days(CFG)}
```

`all_study_days(cfg) -> list[date]` (7 days per Monday) and `in_outage(station, day, cfg) -> bool` also live in `config.py`.

- [ ] **Step 2: Run** `uv run pytest tests/test_config.py -v` — Expected: FAIL (module not found).
- [ ] **Step 3: Implement** `pyproject.toml` (src layout, `[project.scripts] acras = "acras.cli:main"`, deps above, `[tool.pytest.ini_options] pythonpath = ["src"]`) and `config.py`. `data_dir()` defaults to the repo root's `data/` (resolve from `config.py`'s location). `api_key()` reads the env var, else the `ACRAS_API_KEY=` line of `.env` in the current directory; the error message names the variable, never a value.
- [ ] **Step 4: Run** `uv sync && uv run pytest tests/test_config.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `chore: scaffold acras package and config`

### Task 2: SoundBlock and payload parsing

**Files:** Create `src/acras/sound.py`, `tests/test_sound.py`; Modify `tests/helpers.py`

**Interfaces:**
- Produces: `SoundBlock` (frozen): `station: str`, `t: np.ndarray` (int64, sorted, unique epoch s), `lf: int16[n, 801]`, `vlf: int16[n, 200]`, `lf_az: int16[n, 180]`, `lf_el: int16[n, 45]`, `vlf_az: int16[n, 180]`, `vlf_el: int16[n, 45]`; `empty(station) -> SoundBlock`; `parse_sonic_payload(payload: dict | list[dict], station: str) -> SoundBlock`; `save_sound(block, path: Path) -> None`; `load_sound_file(path: Path) -> SoundBlock`; `concat(blocks: list[SoundBlock]) -> SoundBlock`; `slice_time(block, start_ts: int, end_ts: int) -> SoundBlock` (end exclusive).
- `tests/helpers.py` produces `historic_payload(start_ts: int, n: int, **overrides) -> dict` and `last_record(ts: int) -> dict` builders used by later tests.

Payload formats (verified in the audit):
- Historic: `{"lfSpectrogram": [{"startTime": <epoch ms>, "values": [801 ints]}, ...], "vlfSpectrogram": [...], "lfAzimuth": [...], "vlfAzimuth": [...], "lfElevation": [...], "vlfElevation": [...]}`.
- `/last`: one record `{"dateTime": "...Z", "lfSpectrogram": [...], ...}`; a list of such records is also accepted.
- A second is kept only if `lfSpectrogram` has it; other missing streams are zero-filled.

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_historic_joins_streams():
    p = historic_payload(1_784_340_000, n=3)
    p["lfAzimuth"].append({"startTime": 1_784_340_003_000, "values": [0] * 180})  # extra second, no LF
    b = parse_sonic_payload(p, "ACRAS1-8")
    assert b.t.tolist() == [1_784_340_000, 1_784_340_001, 1_784_340_002]
    assert b.lf.shape == (3, 801) and b.lf.dtype == np.int16 and b.lf_el.shape == (3, 45)

def test_parse_missing_stream_zero_filled():
    p = historic_payload(1_784_340_000, n=2); p["vlfAzimuth"] = []
    assert parse_sonic_payload(p, "ACRAS2-8").vlf_az.sum() == 0

def test_parse_last_record():
    b = parse_sonic_payload(last_record(1_784_340_000), "ACRAS1-8")
    assert b.t.tolist() == [1_784_340_000] and b.vlf.shape == (1, 200)

def test_save_load_roundtrip(tmp_path):
    b = parse_sonic_payload(historic_payload(1_784_340_000, n=5), "ACRAS1-8")
    save_sound(b, tmp_path / "x.npz"); c = load_sound_file(tmp_path / "x.npz")
    assert c.station == b.station and np.array_equal(c.lf, b.lf) and np.array_equal(c.t, b.t)

def test_concat_dedupes_and_sorts():
    a = parse_sonic_payload(historic_payload(100, n=3), "ACRAS1-8")
    b = parse_sonic_payload(historic_payload(101, n=3), "ACRAS1-8")
    assert concat([b, a]).t.tolist() == [100, 101, 102, 103]

def test_slice_end_exclusive():
    a = parse_sonic_payload(historic_payload(100, n=10), "ACRAS1-8")
    assert slice_time(a, 102, 105).t.tolist() == [102, 103, 104]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_sound.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `sound.py`. `save_sound` uses `np.savez_compressed` with keys `t, lf, vlf, lf_az, lf_el, vlf_az, vlf_el, station`.
- [ ] **Step 4: Run** `uv run pytest tests/test_sound.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add SoundBlock and sonic payload parsing`

### Task 3: API client

**Files:** Create `src/acras/api.py`, `tests/test_api.py`; Modify `tests/helpers.py` (add `FakeOpener`)

**Interfaces:**
- Consumes: `CFG`, `api_key()`, `parse_sonic_payload`, `concat`.
- Produces: `ApiClient(key: str, base: str = CFG.api_base, opener: Callable = urllib.request.urlopen, sleep: Callable[[float], None] = time.sleep, max_tries: int = 60)` with `get_json(path: str, params: dict[str, str]) -> Any`; `iso(ts: int) -> str` (`YYYY-MM-DDTHH:MM:SSZ`); `chunks(start_ts: int, end_ts: int, max_s: int) -> list[tuple[int, int]]`; `fetch_flights(client, start_ts, end_ts) -> list[dict]`; `fetch_sonic(client, station, start_ts, end_ts) -> SoundBlock`; `fetch_meteo(client, start_ts, end_ts) -> list[dict]`.
- `tests/helpers.py` adds `FakeOpener(responses: list[tuple[int, dict | list, dict[str, str]]])` recording each `Request` it receives.

Behaviour: HTTP 429 → sleep `float(Retry-After or 5)` and retry; `URLError`/`TimeoutError` → sleep `5 * attempt` and retry; other HTTP errors → `RuntimeError(f"{path} {params.get('from')}: HTTP {code}")`; give up after `max_tries`. `__repr__` shows base only. Flights and sound chunked by 3600 s, meteo by 86400 s.

- [ ] **Step 1: Write the failing tests**

```python
def test_429_honours_retry_after():
    op = FakeOpener([(429, {}, {"Retry-After": "7"}), (200, [{"a": 1}], {})]); slept = []
    c = ApiClient("SECRET", opener=op, sleep=slept.append)
    assert c.get_json("flight-data/historic", {"from": "x"}) == [{"a": 1}] and slept == [7.0]

def test_http_error_hides_key():
    c = ApiClient("SECRET", opener=FakeOpener([(500, {}, {})]), sleep=lambda s: None)
    with pytest.raises(RuntimeError) as e:
        c.get_json("zones", {})
    assert "SECRET" not in str(e.value) and "SECRET" not in repr(c)

def test_key_only_in_header():
    op = FakeOpener([(200, [], {})]); ApiClient("SECRET", opener=op).get_json("zones", {"a": "b"})
    req = op.requests[0]
    assert req.get_header("X-api-key") == "SECRET" and "SECRET" not in req.full_url

def test_chunks_end_exclusive():
    assert chunks(0, 9000, 3600) == [(0, 3600), (3600, 7200), (7200, 9000)]

def test_fetch_sonic_joins_hour_chunks():
    op = FakeOpener([(200, historic_payload(0, n=3600), {}), (200, historic_payload(3600, n=10), {})])
    b = fetch_sonic(ApiClient("k", opener=op), "ACRAS1-8", 0, 3610)
    assert len(b.t) == 3610 and "from=1970-01-01T01%3A00%3A00Z" in op.requests[1].full_url
```

- [ ] **Step 2: Run** `uv run pytest tests/test_api.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `api.py` (stdlib `urllib` only).
- [ ] **Step 4: Run** `uv run pytest tests/test_api.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add serial API client with 429 handling`

### Task 4: Aircraft types

**Files:** Create `src/acras/aircraft_types.py`, `src/acras/resources/icao_types.csv`, `tests/test_aircraft_types.py`

**Interfaces:**
- Produces: `AircraftClass(StrEnum)`: `PROP, JET, HELI, OTHER, GROUND, UNKNOWN`; `build_type_table(json_path: Path, csv_path: Path) -> None` (columns `Designator,Description`, first row per designator wins); `load_type_table() -> dict[str, str]` (reads the packaged CSV, cached); `classify(type_code: str | None, category: str | None) -> AircraftClass`.

Rules: `GND` → GROUND; `ULAC` → PROP; description `H..` → HELI; first char in `LAS` and third in `PTE` → PROP; third `J` → JET; other known codes → OTHER; missing code with category `A7` → HELI; missing or unmapped code otherwise → UNKNOWN.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("code,cat,expected", [
    ("PC12", None, "PROP"), ("P28A", None, "PROP"), ("DH8D", None, "PROP"), ("A320", None, "JET"),
    ("EC35", None, "HELI"), ("ULAC", None, "PROP"), ("GND", None, "GROUND"),
    (None, "A7", "HELI"), (None, "A1", "UNKNOWN"), ("ZZZZ", None, "UNKNOWN")])
def test_classify(code, cat, expected):
    assert classify(code, cat) == expected

def test_build_type_table(tmp_path):
    src = tmp_path / "t.json"
    src.write_text(json.dumps([{"Designator": "AAAA", "Description": "L1P"}, {"Designator": "AAAA", "Description": "L2J"}]))
    build_type_table(src, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().splitlines() == ["Designator,Description", "AAAA,L1P"]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_aircraft_types.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement**, then generate the CSV once: `uv run python -c "from acras.aircraft_types import build_type_table as b; from pathlib import Path; b(Path('data/ref/icao_types.json'), Path('src/acras/resources/icao_types.csv'))"`. If `data/ref/icao_types.json` is missing, fetch it with `curl -sS -X POST -H 'Content-Length: 0' https://doc8643.icao.int/external/aircrafttypes -o data/ref/icao_types.json`. Include the CSV as package data in `pyproject.toml`.
- [ ] **Step 4: Run** `uv run pytest tests/test_aircraft_types.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add ICAO aircraft type classification`

### Task 5: Geometry and sound delay

**Files:** Create `src/acras/geometry.py`, `tests/test_geometry.py`; Modify `tests/helpers.py` (add `straight_track`)

**Interfaces:**
- Produces: `Geo(NamedTuple)`: `horiz_km, slant_km, azimuth_deg, elevation_deg` (arrays); `station_geometry(lat, lon, alt_m, station: Station) -> Geo` (spherical earth, R = 6371 km; NaN altitude → `slant_km = horiz_km`, `elevation_deg = NaN`); `speed_of_sound(temp_c: float) -> float` (`331.3 * sqrt(1 + T/273.15)` m/s); `interpolate_tracks(points: pd.DataFrame, gap_s: int) -> pd.DataFrame`; `apparent_geometry(track_1s: pd.DataFrame, station: Station, temp_c: float, delta_s: float) -> pd.DataFrame`.
- `points` columns: `icao24, ts (float), lat, lon, alt_m, on_ground, cls`. `interpolate_tracks` returns the same columns at integer `ts` plus `seg` (int), never bridging gaps > `gap_s`; `on_ground`/`cls` forward-filled.
- `apparent_geometry` returns one row per aircraft per **sound second**: `icao24, seg, ts_sound (int), slant_km, azimuth_deg, elevation_deg, on_ground, cls`.
- `tests/helpers.py` adds `straight_track(station, closest_km, alt_m, speed_ms, t_closest, duration_s, cls="PROP", icao24="abc123") -> pd.DataFrame` (points every 1 s, flying east, closest approach due south of the station).

Algorithm for `apparent_geometry` (per `icao24, seg`): compute `t_arr = ts + slant_km * 1000 / c + delta_s`; keep the strictly increasing part of `t_arr`; interpolate `slant_km`, `elevation_deg` and unwrapped `azimuth_deg` at the integer seconds `ceil(min t_arr) … floor(max t_arr)`; wrap azimuth back to [0, 360).

- [ ] **Step 1: Write the failing tests**

```python
def test_bearings_and_elevation():
    st = CFG.stations["ACRAS1-8"]
    north = station_geometry(np.array([st.lat + 1 / 111.2]), np.array([st.lon]), np.array([st.alt_m]), st)
    east = station_geometry(np.array([st.lat]), np.array([st.lon + 1 / 76.7]), np.array([st.alt_m]), st)
    up = station_geometry(np.array([st.lat]), np.array([st.lon]), np.array([st.alt_m + 1000]), st)
    assert north.azimuth_deg[0] == pytest.approx(0, abs=0.5)
    assert east.azimuth_deg[0] == pytest.approx(90, abs=0.5)
    assert up.elevation_deg[0] == pytest.approx(90, abs=0.1) and up.slant_km[0] == pytest.approx(1.0, abs=1e-3)

def test_null_altitude_uses_horizontal():
    st = CFG.stations["ACRAS1-8"]
    g = station_geometry(np.array([st.lat]), np.array([st.lon + 1 / 76.7]), np.array([np.nan]), st)
    assert g.slant_km[0] == pytest.approx(g.horiz_km[0]) and np.isnan(g.elevation_deg[0])

def test_speed_of_sound():
    assert speed_of_sound(20.0) == pytest.approx(343.2, abs=0.1)

def test_interpolation_does_not_bridge_gaps():
    pts = pd.concat([straight_track(CFG.stations["ACRAS1-8"], 2, 1000, 60, 0, 60),
                     straight_track(CFG.stations["ACRAS1-8"], 2, 1000, 60, 500, 60)])
    out = interpolate_tracks(pts.iloc[::5], gap_s=120)
    assert out["seg"].nunique() == 2 and not out["ts"].between(40, 460, inclusive="neither").any()

def test_apparent_delay_for_hovering_source():
    st = CFG.stations["ACRAS1-8"]
    trk = straight_track(st, closest_km=3.4320, alt_m=st.alt_m, speed_ms=0.0, t_closest=1000, duration_s=60)
    app = apparent_geometry(interpolate_tracks(trk, 120), st, temp_c=20.0, delta_s=-2.0)
    assert app["ts_sound"].min() == trk["ts"].min() + 10 - 2  # 3.432 km / 343.2 m/s = 10 s
```

- [ ] **Step 2: Run** `uv run pytest tests/test_geometry.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `geometry.py` (numpy vectorised; azimuth clockwise from true north).
- [ ] **Step 4: Run** `uv run pytest tests/test_geometry.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add station geometry and sound-delay mapping`

### Task 6: Flights — rolling batches and passes

**Files:** Create `src/acras/flights.py`, `tests/test_flights.py`; Modify `src/acras/cli.py`, `tests/helpers.py` (add `flight_row(...)`, `FakeClient`)

**Interfaces:**
- Consumes: `ApiClient`, `fetch_flights`, `classify`, `station_geometry`, `chunks`, `CFG`.
- Produces: `reduce_flight_batch(rows: list[dict], cfg: Config) -> pd.DataFrame` (columns `icao24, callsign, type_code, category, cls, ts, lat, lon, alt_m, on_ground, source`); `download_flights(client, start_ts: int, end_ts: int, cfg: Config) -> int` (hours fetched); `load_tracks(cfg, start_ts: int, end_ts: int) -> pd.DataFrame`; `build_passes(tracks: pd.DataFrame, cfg: Config) -> pd.DataFrame`.
- Files: reduced tracks `data/raw/flights/tracks/{YYYY-MM-DD}/{HH}.parquet`; progress `data/raw/flights/_done.txt` (one ISO hour per line, appended only after the hour's parquet is written; empty hours write an empty parquet); passes `data/interim/passes.parquet`.
- Passes columns: `pass_id (f"{station}|{icao24}|{start_ts}")`, `station, icao24, callsign, type_code, cls, start_ts, end_ts, tmin_ts, min_slant_km, elev_at_min_deg, airborne (any point not on ground)`.
- CLI: `acras download-flights --start YYYY-MM-DD --end YYYY-MM-DD` (end exclusive, days), `acras build-passes`.

`reduce_flight_batch`: time = `positionDateTime` else `dateTime` (pandas `format="ISO8601"`); drop rows without lat/lon; dedupe on `(icao24, positionDateTime)` across all sources; `alt_m` = `geoAltitudeM` else `baroAltitudeM`; keep a row if its slant range to **either** station ≤ `cfg.keep_km`. Raw rows are released before returning.

`build_passes` (simplification of spec 6.1 step 2: passes are built from the reduced tracks after download, not during it, so a resumed download needs no cross-batch state): per station, per `icao24`, rows within `keep_km` of that station, split where consecutive `ts` differ by > `cfg.pass_gap_s`.

- [ ] **Step 1: Write the failing tests**

```python
def test_reduce_dedupes_cross_source():
    r = [flight_row(source="OPENSKY", pos="2026-07-18T10:00:00Z"), flight_row(source="ADSB_RECEIVER", pos="2026-07-18T10:00:00Z")]
    assert len(reduce_flight_batch(r, CFG)) == 1

def test_reduce_drops_far_points_and_falls_back_to_baro():
    r = [flight_row(km_east=2, geo=None, baro=900.0), flight_row(km_east=20)]
    out = reduce_flight_batch(r, CFG)
    assert len(out) == 1 and out["alt_m"].iloc[0] == 900.0

def test_download_resumes(tmp_cfg):
    c = FakeClient(hours=3); download_flights(c, T0, T0 + 3 * 3600, tmp_cfg)
    c2 = FakeClient(hours=3); assert download_flights(c2, T0, T0 + 3 * 3600, tmp_cfg) == 0 and c2.calls == 0

def test_crash_mid_run_then_resume_no_duplicates(tmp_cfg):
    with pytest.raises(RuntimeError):
        download_flights(FakeClient(hours=3, fail_at=1), T0, T0 + 3 * 3600, tmp_cfg)
    download_flights(FakeClient(hours=3), T0, T0 + 3 * 3600, tmp_cfg)
    t = load_tracks(tmp_cfg, T0, T0 + 3 * 3600)
    assert not t.duplicated(["icao24", "ts"]).any()

def test_build_passes_splits_on_gap():
    tr = tracks_for([(0, 60), (700, 760)])  # same aircraft, two visits 10 min apart
    assert (build_passes(tr, CFG)["station"] == "ACRAS1-8").sum() == 2

def test_pass_across_midnight_single_row():
    tr = tracks_for([(MIDNIGHT - 30, MIDNIGHT + 30)])
    p = build_passes(tr, CFG); assert (p["station"] == "ACRAS1-8").sum() == 1

def test_pass_min_slant_and_elevation():
    p = build_passes(tracks_for([(0, 120)], closest_km=1.0, alt_m=1460.8), CFG).query("station == 'ACRAS1-8'")
    assert p["min_slant_km"].iloc[0] == pytest.approx(1.414, abs=0.05)
    assert p["elev_at_min_deg"].iloc[0] == pytest.approx(45, abs=2)
```

(`tmp_cfg` fixture: `dataclasses.replace(CFG)` with `ACRAS_DATA_DIR` set to `tmp_path`; `tracks_for` builds reduced-track frames from `straight_track` in `tests/helpers.py`.)

- [ ] **Step 2: Run** `uv run pytest tests/test_flights.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `flights.py` and the two CLI subcommands.
- [ ] **Step 4: Run** `uv run pytest tests/test_flights.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: download flights in rolling hourly batches and build passes`

### Task 7: Meteo

**Files:** Create `src/acras/meteo.py`, `tests/test_meteo.py`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `fetch_meteo`, `CFG`.
- Produces: `reduce_meteo(rows: list[dict], cfg) -> pd.DataFrame` (columns `station, ts, temperature_c, wind_speed_kmh, wind_dir_deg, gusts_kmh, humidity_pct, pressure_hpa, cloud_cover_pct`); `download_meteo(client, start_day: date, end_day: date, cfg) -> int` → `data/raw/meteo/{YYYY-MM-DD}.parquet`, skips existing; `load_meteo(cfg, start_ts, end_ts) -> pd.DataFrame`; `temperature_at(meteo: pd.DataFrame, station: str, ts: int, cfg) -> float` (last value at or before `ts`, else `cfg.default_temp_c`).
- CLI: `acras download-meteo --start --end`.

Source fields: `kind == "GRID"` only; `success` true and `content` not null; values from `content.current.{temperature_2m, wind_speed_10m, wind_direction_10m, wind_gusts_10m, relative_humidity_2m, surface_pressure, cloud_cover}`; nearest grid point per station by great-circle distance.

- [ ] **Step 1: Write the failing tests**

```python
def test_nearest_point_per_station():
    rows = [meteo_row(lat=46.31, lon=6.13, temp=5.0), meteo_row(lat=46.40, lon=6.30, temp=-3.0)]
    m = reduce_meteo(rows, CFG)
    assert m.query("station == 'ACRAS1-8'")["temperature_c"].iloc[0] == 5.0

def test_failed_and_profile_records_dropped():
    rows = [meteo_row(success=False, content=None), meteo_row(kind="PROFILE"), meteo_row(temp=4.0)]
    assert reduce_meteo(rows, CFG)["temperature_c"].notna().all() and len(reduce_meteo(rows, CFG)) == 2

def test_temperature_forward_fill_and_default():
    m = reduce_meteo([meteo_row(ts="2026-01-12T10:00:00Z", temp=2.0)], CFG)
    assert temperature_at(m, "ACRAS1-8", ts("2026-01-12T11:30:00Z"), CFG) == 2.0
    assert temperature_at(m, "ACRAS1-8", ts("2026-01-12T09:00:00Z"), CFG) == CFG.default_temp_c
```

- [ ] **Step 2: Run** `uv run pytest tests/test_meteo.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `meteo.py` and the CLI subcommand.
- [ ] **Step 4: Run** `uv run pytest tests/test_meteo.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: download and reduce meteo grid`

### Task 8: Sound slots — plan, download, load

**Files:** Create `src/acras/download.py`, `tests/test_download.py`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `fetch_sonic`, `SoundBlock`, `save_sound`, `load_sound_file`, `concat`, `slice_time`, `CFG`, passes table (Task 6).
- Produces: `SoundSlot(station: str, start_ts: int, end_ts: int, kind: Literal["prop", "other", "none", "eval"])` (frozen); `plan_slots(passes: pd.DataFrame, days: dict[str, list[date]], cfg, seed: int) -> list[SoundSlot]`; `plan_eval_slots(days: list[date], cfg) -> list[SoundSlot]`; `download_slots(client, slots: list[SoundSlot], cfg) -> int` (slots fetched); `load_sound(cfg, station: str, start_ts: int, end_ts: int) -> SoundBlock`; `load_slots(cfg) -> list[SoundSlot]`.
- Files: `data/raw/sound/{station}/{YYYY-MM-DD}/{start_ts}_{end_ts}_{kind}.npz`; slot list `data/interim/slots.parquet`.
- CLI: `acras plan-slots`, `acras download-sound`, `acras download-eval`.

Planning rules (per station, per selected day):
- `prop`: every PROP pass with `airborne` and `min_slant_km ≤ cfg.outer_km["PROP"]` → `[start_ts − hum_window_s − slot_pad_s, end_ts + slot_pad_s]`.
- `other`: up to `cfg.other_slots_per_day` JET/HELI passes with `min_slant_km ≤ cfg.core_km`, chosen with `np.random.default_rng(seed)`; same padding. (Deliberate deviation from spec 6.7 "all JET/HELI passes": ACRAS2-8 sees 170–260 jets a day, ≈ 16 h of sound; the cap keeps storage near 20 MB per station-day. Raise it if disk allows.)
- `none`: `cfg.none_slots_per_day` distinct random hours; in each, a random start `s` → `[s − hum_window_s, s + none_slot_s]`.
- Overlapping or touching slots of one station are merged (kind priority `prop > other > none`).
- `eval`: whole UTC days for both stations.

- [ ] **Step 1: Write the failing tests**

```python
def test_plan_is_deterministic_and_merges():
    a = plan_slots(PASSES, DAYS, CFG, seed=0); b = plan_slots(PASSES, DAYS, CFG, seed=0)
    assert a == b
    for st in CFG.stations:
        s = sorted((x for x in a if x.station == st), key=lambda x: x.start_ts)
        assert all(p.end_ts < q.start_ts for p, q in zip(s, s[1:]))

def test_prop_slot_has_hum_history():
    s = [x for x in plan_slots(ONE_PROP_PASS, DAYS, CFG, 0) if x.kind == "prop"][0]
    assert s.start_ts == ONE_PROP_PASS["start_ts"].iloc[0] - CFG.hum_window_s - CFG.slot_pad_s

def test_none_slot_count():
    s = plan_slots(NO_PASSES, {"ACRAS1-8": [date(2026, 1, 12)]}, CFG, 0)
    assert sum(x.kind == "none" for x in s) == CFG.none_slots_per_day

def test_download_skips_existing(tmp_cfg):
    download_slots(FakeSonicClient(), SLOTS, tmp_cfg)
    c = FakeSonicClient(); assert download_slots(c, SLOTS, tmp_cfg) == 0 and c.calls == 0

def test_empty_slot_marked_done(tmp_cfg):
    download_slots(FakeSonicClient(empty=True), SLOTS[:1], tmp_cfg)
    c = FakeSonicClient(); assert download_slots(c, SLOTS[:1], tmp_cfg) == 0

def test_load_sound_spans_files(tmp_cfg):
    download_slots(FakeSonicClient(), ADJACENT_SLOTS, tmp_cfg)
    b = load_sound(tmp_cfg, "ACRAS1-8", ADJACENT_SLOTS[0].start_ts, ADJACENT_SLOTS[1].end_ts)
    assert len(b.t) == ADJACENT_SLOTS[1].end_ts - ADJACENT_SLOTS[0].start_ts
```

- [ ] **Step 2: Run** `uv run pytest tests/test_download.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `download.py` and the three CLI subcommands. Empty responses are saved as empty blocks (logged as a warning) so they count as done.
- [ ] **Step 4: Run** `uv run pytest tests/test_download.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: plan and download sound slots`

### Task 9: Quality gate

**Files:** Create `src/acras/quality.py`, `tests/test_quality.py`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `CFG`, `in_outage`, `all_study_days`, `SoundBlock`, `load_sound`.
- Produces: `excluded_day(station: str, day: date, cfg) -> bool`; `excluded_hour(ts: int, cfg) -> bool` (`missing_hours_utc`); `hour_completeness(block: SoundBlock) -> pd.DataFrame` (`hour_ts, n_records, complete`); `fault_flag(block: SoundBlock, cfg) -> bool` (median over the block's seconds in `fault_hours_utc` of the mean LF level 400–800 Hz > `cfg.fault_db`; False if no such seconds); `select_days(cfg) -> dict[str, list[date]]` (study days minus excluded days per station, minus station-days with `fault == True` in `data/interim/quality.parquet` when that file exists — spec 6.2 "fault period kept out of training"); `quality_report(cfg) -> pd.DataFrame` (per station-day: n_records, complete hours, fault flag) written to `data/interim/quality.parquet`.
- CLI: `acras quality`.

- [ ] **Step 1: Write the failing tests**

```python
def test_outage_and_missing_days():
    assert excluded_day("ACRAS2-8", date(2025, 11, 1), CFG) and not excluded_day("ACRAS1-8", date(2025, 11, 1), CFG)
    assert excluded_day("ACRAS1-8", date(2025, 12, 1), CFG)

def test_dst_hour_excluded():
    assert excluded_hour(ts("2026-10-25T01:30:00Z"), CFG) and not excluded_hour(ts("2026-10-25T02:30:00Z"), CFG)

def test_fault_flag():
    assert fault_flag(night_block(level_db=-50), CFG) and not fault_flag(night_block(level_db=-110), CFG)

def test_hour_completeness():
    q = hour_completeness(block_with_seconds(3590))
    assert q["n_records"].iloc[0] == 3590 and not q["complete"].iloc[0]

def test_select_days_counts(tmp_cfg):
    d = select_days(tmp_cfg); assert len(d["ACRAS1-8"]) == 70 and len(d["ACRAS2-8"]) == 70

def test_select_days_drops_faulty(tmp_cfg):
    write_quality(tmp_cfg, [("ACRAS2-8", date(2026, 7, 14), True)])
    assert date(2026, 7, 14) not in select_days(tmp_cfg)["ACRAS2-8"]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_quality.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `quality.py` and the CLI subcommand.
- [ ] **Step 4: Run** `uv run pytest tests/test_quality.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add data quality gate`

---

## Stream L — Labels

### Task 10: Per-second labels

**Files:** Create `src/acras/labels.py`, `tests/test_labels.py`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `interpolate_tracks`, `apparent_geometry`, `load_tracks`, `load_meteo`, `temperature_at`, `excluded_hour`, `CFG`.
- Produces: `Label(IntEnum)`: `NONE = 0, PROP = 1, OTHER = 2, UNSURE = 3`; `label_station_day(station: Station, day: date, tracks_1s: pd.DataFrame, temp_c: float, delta_s: float, cfg, sweep: np.ndarray | None = None) -> pd.DataFrame` with 86 400 rows: `ts, label (int8), prop_icao (str | None), nearest_km (float), nearest_cls (str)`; `apply_audibility(labels: pd.DataFrame, inaudible: pd.DataFrame) -> pd.DataFrame` (`inaudible` columns `icao24, start_ts, end_ts` in sound time); `load_labels(cfg, station, day) -> pd.DataFrame`.
- Files: `data/interim/labels/{station}/{YYYY-MM-DD}.parquet`.
- CLI: `acras label` (all selected days; tracks loaded for day − 600 s … day + 86 400 s; uses `data/interim/calibration.json` for `delta_s` and inaudible passes if present, else `CFG.delta_offset_s`).

Rules per sound second, from `apparent_geometry` rows (airborne unless `on_ground`):
1. `prop_core`: a PROP aircraft, airborne, `slant_km ≤ core_km`, `elevation_deg ≥ elev_cutoff_deg`.
2. `other_core`: a JET or HELI aircraft, airborne, `slant_km ≤ core_km`.
3. `near`: any aircraft within its radius: on the ground → `ground_outer_km`; else `outer_km[cls]` (GROUND class → `ground_outer_km`).
4. Label: PROP if `prop_core` and no other aircraft in `near`; OTHER if `other_core` and no PROP in `near`; NONE if not `near`; otherwise UNSURE.
5. Margins: NONE seconds within `margin_s` of any non-NONE second → UNSURE; PROP and OTHER seconds within `margin_s` of a second with a different label → UNSURE.
6. `sweep[i]` true on a NONE second → UNSURE. Seconds in `excluded_hour` → UNSURE.

- [ ] **Step 1: Write the failing tests** (synthetic tracks from `straight_track`, `temp_c = 20`, `delta_s = 0`)

```python
def lab(*tracks, **kw):
    t = interpolate_tracks(pd.concat(tracks), CFG.pass_gap_s)
    return label_station_day(ST1, DAY, t, 20.0, 0.0, CFG, **kw).set_index("ts")["label"]

def test_prop_overhead_core_margin_and_none():
    L = lab(straight_track(ST1, closest_km=0.0, alt_m=ST1.alt_m + 1000, speed_ms=60, t_closest=NOON, duration_s=600))
    assert L[NOON + 3] == Label.PROP            # ~1 km away, ~3 s delay
    assert L[NOON - 3600] == Label.NONE
    assert (L.loc[NOON - 200: NOON + 200] == Label.UNSURE).any()   # margin band exists

def test_prop_and_jet_together_is_unsure():
    L = lab(straight_track(ST1, 1.0, 1500, 60, NOON, 600), straight_track(ST1, 1.5, 1500, 70, NOON, 600, cls="JET", icao24="j1"))
    assert L[NOON + 3] == Label.UNSURE

def test_per_class_outer_radius():
    assert lab(straight_track(ST1, 8.0, 1500, 70, NOON, 300, cls="JET"))[NOON + 25] == Label.UNSURE
    assert lab(straight_track(ST1, 8.0, 1500, 70, NOON, 300, cls="HELI"))[NOON + 25] == Label.NONE

def test_prop_between_core_and_outer_is_unsure():
    assert lab(straight_track(ST1, 4.0, 1000, 60, NOON, 300))[NOON + 12] == Label.UNSURE

def test_low_elevation_prop_is_unsure():
    assert lab(straight_track(ST1, 2.0, ST1.alt_m + 200, 60, NOON, 300))[NOON + 6] == Label.UNSURE

def test_unknown_type_null_altitude_is_unsure():
    t = straight_track(ST1, 2.0, np.nan, 60, NOON, 300, cls="UNKNOWN")
    assert lab(t)[NOON + 6] == Label.UNSURE

def test_ground_radius():
    t = straight_track(ST1, 4.0, ST1.alt_m, 5, NOON, 300, cls="JET").assign(on_ground=True)
    assert lab(t)[NOON + 12] == Label.UNSURE
    assert lab(t.assign(lat=t["lat"] - 3 / 111.2))[NOON + 21] == Label.NONE   # now ~7 km

def test_sweep_vetoes_none():
    sweep = np.zeros(86_400, bool); sweep[3600] = True
    assert lab(straight_track(ST1, 0, 2000, 60, NOON, 60), sweep=sweep)[DAY_TS + 3600] == Label.UNSURE

def test_labels_use_previous_day_tracks():
    L = lab(straight_track(ST1, 1.0, 1500, 60, DAY_TS - 5, 60))
    assert L[DAY_TS + 2] != Label.NONE

def test_apply_audibility():
    L = label_station_day(ST1, DAY, interpolate_tracks(straight_track(ST1, 1.0, 1500, 60, NOON, 300), 120), 20.0, 0.0, CFG)
    out = apply_audibility(L, pd.DataFrame({"icao24": ["abc123"], "start_ts": [NOON - 300], "end_ts": [NOON + 300]}))
    assert not (out["label"] == Label.PROP).any()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_labels.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `labels.py` (vectorise per aircraft with numpy over the 86 400-second grid; margin via a moving max over boolean masks) and the CLI subcommand.
- [ ] **Step 4: Run** `uv run pytest tests/test_labels.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: label every second from ADS-B geometry`

### Task 11: Delay calibration and audibility

**Files:** Create `src/acras/calibrate.py`, `tests/test_calibrate.py`; Modify `src/acras/cli.py`, `tests/helpers.py` (add `block_following(track, station, delta_s)`)

**Interfaces:**
- Consumes: `SoundBlock`, `apparent_geometry`, `interpolate_tracks`, `load_sound`, passes table, `temperature_at`, `CFG`.
- Produces: `measured_direction(block: SoundBlock) -> pd.DataFrame` (`ts, az_deg = argmax(lf_az) * 2, el_deg = argmax(lf_el) * 2, peak = max(lf_az), level_db = mean LF 50–400 Hz`); `PassAgreement` (frozen: `n_seconds, n_agree, median_az_err, median_el_err`); `pass_agreement(app: pd.DataFrame, meas: pd.DataFrame, cfg) -> PassAgreement`; `is_audible(a: PassAgreement, cfg) -> bool` (`n_agree ≥ audible_min_seconds`); `fit_delta(pairs: list[tuple[pd.DataFrame, SoundBlock]], station: Station, temp_c: float, cfg, grid: np.ndarray = np.arange(-10, 11)) -> float` (`pairs` = 1-s track of one pass + its sound); `calibrate(cfg) -> dict` writing `data/interim/calibration.json` (`{"delta_s": {station: float}, "n_passes": {station: int}}`) and `data/interim/inaudible.parquet`.
- CLI: `acras calibrate` (uses PROP and JET passes with `min_slant_km ≤ core_km` from the study days).

A second agrees when `slant_km ≤ core_km` and either (`elevation_deg < overhead_elev_deg` and circular azimuth error ≤ `audible_az_tol_deg`) or (`elevation_deg ≥ overhead_elev_deg` and elevation error ≤ `audible_el_tol_deg` and `level_db` ≥ trailing-120-s median + `audible_level_db`).

- [ ] **Step 1: Write the failing tests**

```python
def test_measured_direction_bins():
    m = measured_direction(block_with_peak(az_bin=45, el_bin=10))
    assert m["az_deg"].iloc[0] == 90 and m["el_deg"].iloc[0] == 20

def test_fit_delta_recovers_offset():
    trk = interpolate_tracks(straight_track(ST1, 1.0, ST1.alt_m + 800, 60, NOON, 400), 120)
    blk = block_following(trk, ST1, delta_s=-2.0, temp_c=20.0)
    assert fit_delta([(trk, blk)], ST1, 20.0, CFG) == -2.0

def test_random_directions_not_audible():
    trk = interpolate_tracks(straight_track(ST1, 1.0, ST1.alt_m + 800, 60, NOON, 400), 120)
    app = apparent_geometry(trk, ST1, 20.0, -2.0)
    assert not is_audible(pass_agreement(app, measured_direction(random_block(trk)), CFG), CFG)

def test_overhead_pass_audible_by_elevation_and_level():
    trk = interpolate_tracks(straight_track(ST1, 0.0, ST1.alt_m + 600, 50, NOON, 400), 120)
    blk = block_following(trk, ST1, delta_s=0.0, temp_c=20.0, az_noise=True, level_rise_db=20)
    assert is_audible(pass_agreement(apparent_geometry(trk, ST1, 20.0, 0.0), measured_direction(blk), CFG), CFG)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_calibrate.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `calibrate.py` and the CLI subcommand.
- [ ] **Step 4: Run** `uv run pytest tests/test_calibrate.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: calibrate sound delay and flag audible passes`

---

## Stream B — Background, dataset, baseline

### Task 12: Background — preprocessing, noise map, sweeping source

**Files:** Create `src/acras/background.py`, `tests/test_background.py`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `SoundBlock`, `load_sound`, `load_labels`, `season_of`, `CFG`.
- Produces: `Features1s` (frozen): `station: str, t: int64[n], spec: float32[n, 163], az: float32[n, 180], el: float32[n, 45], hum_ok: bool[n]`; `preprocess(block: SoundBlock, cfg) -> Features1s`; `NoiseMap` (frozen): `station, season, density: float32[180, 45]` (sums to 1); `build_noise_map(feats: list[Features1s], masks: list[np.ndarray], station: str, season: str) -> NoiseMap`; `noise_density(nm: NoiseMap, az_bin: np.ndarray, el_bin: np.ndarray) -> np.ndarray`; `sweep_mask(feats: Features1s, nm: NoiseMap | None, cfg) -> np.ndarray` (bool[n]); `save_noise_map(nm, path)`, `load_noise_map(path) -> NoiseMap`.
- CLI: `acras noise-maps` — label-cleaning maps per (station, season) from NONE seconds of all study days → `data/interim/noise_maps/{station}_{season}.npz` (used by `acras label` for the sweep veto; model-input maps are rebuilt per fold in Task 18).

`spec` layout: LF bins 35–649 Hz averaged in 5-Hz groups (123 columns) then VLF 0–39.8 Hz averaged in 1-Hz groups (40 columns), all hum-removed. Hum removal: subtract, per column, the median over the previous `hum_window_s` seconds of **present** seconds (past only, expanding at the start), recomputed every `hum_step_s` seconds and held in between; `hum_ok` = at least `hum_min_history_s` seconds of history. Sweep: elevation peak ≥ `elev_cutoff_deg`, `peak ≥ sweep_min_peak`, noise density at the peak < `noise_density_max` (skip this test when `nm` is None), and over the trailing `sweep_window_s` seconds the unwrapped azimuth peak fits a line with |slope| in [`sweep_min_deg_s`, `sweep_max_deg_s`] and median absolute residual ≤ `sweep_resid_deg`.

- [ ] **Step 1: Write the failing tests**

```python
def test_spec_shape():
    assert preprocess(synthetic_block(n=900), CFG).spec.shape == (900, 163)

def test_hum_removed_transient_kept():
    f = preprocess(synthetic_block(n=1800, tone_hz=395, burst=(1500, 1510, 200, 25)), CFG)
    col395, col200 = (395 - 35) // 5, (200 - 35) // 5
    assert abs(f.spec[1400, col395]) < 3 and f.spec[1505, col200] > 15

def test_past_only():
    a = synthetic_block(n=1200); b = with_changed_tail(a, from_index=1000)
    assert np.array_equal(preprocess(a, CFG).spec[:1000], preprocess(b, CFG).spec[:1000])

def test_hum_ok_needs_history():
    f = preprocess(synthetic_block(n=300), CFG)
    assert not f.hum_ok[: CFG.hum_min_history_s].any() and f.hum_ok[CFG.hum_min_history_s:].all()

def test_noise_map_peak_at_fixed_source():
    f = preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), CFG)
    nm = build_noise_map([f], [np.ones(600, bool)], "ACRAS1-8", "winter")
    assert np.unravel_index(nm.density.argmax(), nm.density.shape) == (120, 16)

def test_sweep_mask():
    nm = build_noise_map([preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), CFG)], [np.ones(600, bool)], "ACRAS1-8", "winter")
    moving = preprocess(synthetic_block(n=600, az_ramp_deg_s=2.0, el_bin=15), CFG)
    fixed = preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), CFG)
    low = preprocess(synthetic_block(n=600, az_ramp_deg_s=2.0, el_bin=2), CFG)
    assert sweep_mask(moving, nm, CFG)[300:].mean() > 0.8
    assert not sweep_mask(fixed, nm, CFG).any() and not sweep_mask(low, nm, CFG).any()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_background.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `background.py` and the CLI subcommand.
- [ ] **Step 4: Run** `uv run pytest tests/test_background.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add hum removal, noise maps and sweeping-source mask`

### Task 13: Dataset — windows, sampling, groups

**Files:** Create `src/acras/dataset.py`, `src/acras/models/__init__.py`, `tests/test_dataset.py`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `Features1s`, `preprocess`, `load_sound`, `load_slots`, `load_labels`, `Label`, `season_of`, `CFG`.
- Produces:
  - `WindowArrays` (frozen): `spec: [n, W, 163]`, `az: [n, W, 180]`, `el: [n, W, 45]` (float16 on disk, float32 when fed to a model).
  - `WindowSet` (frozen): `x: WindowArrays, y: int8[n]` (1 = PROP, 0 = NONE or OTHER), `label: int8[n], station: str[n], ts: int64[n]` (window end), `week: str[n]` (Monday ISO), `group: int8[n]`.
  - `sliding_windows(f: Features1s, ends: np.ndarray, W: int) -> tuple[WindowArrays, np.ndarray]` — window = seconds `end − W + 1 … end`; valid only if all W seconds exist and `hum_ok[end]`.
  - `sample_ends(labels: pd.DataFrame, f: Features1s, cfg, rng) -> np.ndarray` — PROP and OTHER seconds every `train_stride_s`; NONE seconds sampled at random up to `neg_pos_ratio × (#PROP ends)` minus #OTHER ends; UNSURE never.
  - `week_groups(cfg) -> dict[str, int]` — i-th summer Monday and i-th winter Monday (sorted) share group i (0–4).
  - `fold_split(k: int, n_groups: int) -> tuple[list[int], int, int]` — `(train_groups, val_group = (k + 1) % n, test_group = k)`.
  - `build_dataset(cfg) -> None` → `data/processed/windows/{station}/{week}.npz` (uncompressed, float16).
  - `load_windows(cfg, groups: Iterable[int], stations: Iterable[str] | None = None) -> WindowSet`.
  - `models/__init__.py`: `class WindowModel(Protocol)`: `fit(self, train: WindowSet, val: WindowSet) -> None`; `predict_proba(self, x: WindowArrays) -> np.ndarray`; `save(self, path: Path) -> None`; `@classmethod load(cls, path: Path) -> "WindowModel"`.
- CLI: `acras build-dataset`.

- [ ] **Step 1: Write the failing tests**

```python
def test_window_uses_only_past_seconds():
    f = features_with_ramp(n=100)          # spec[:, 0] == t - t0
    x, ok = sliding_windows(f, np.array([f.t[0] + 99]), CFG.window_s)
    assert ok[0] and x.spec[0, -1, 0] == 99 and x.spec[0, 0, 0] == 99 - CFG.window_s + 1

def test_window_with_gap_is_invalid():
    f = drop_seconds(features_with_ramp(n=100), [90])
    _, ok = sliding_windows(f, np.array([f.t[0] + 99]), CFG.window_s)
    assert not ok[0]

def test_sampling_ratio_and_no_unsure():
    ends = sample_ends(LABELS_10_PROP_100_NONE_20_UNSURE, FEATS, CFG, np.random.default_rng(0))
    lab = label_at(ends)
    assert (lab == Label.UNSURE).sum() == 0 and (lab == Label.NONE).sum() == CFG.neg_pos_ratio * (lab == Label.PROP).sum() - (lab == Label.OTHER).sum()

def test_week_groups_mix_seasons():
    g = week_groups(CFG)
    for k in range(CFG.n_groups):
        weeks = [w for w, v in g.items() if v == k]
        assert sorted(season_of(ts(w)) for w in weeks) == ["summer", "winter"]

def test_fold_split():
    tr, va, te = fold_split(4, 5)
    assert (va, te) == (0, 4) and sorted(tr + [va, te]) == [0, 1, 2, 3, 4]
```

- [ ] **Step 2: Run** `uv run pytest tests/test_dataset.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `dataset.py`, `models/__init__.py`, and the CLI subcommand.
- [ ] **Step 4: Run** `uv run pytest tests/test_dataset.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: build training windows and week-grouped folds`

### Task 14: Features and gradient-boosting baseline

**Files:** Create `src/acras/models/features.py`, `src/acras/models/baseline.py`, `tests/test_baseline.py`

**Interfaces:**
- Consumes: `WindowArrays`, `WindowSet`, `WindowModel`, `NoiseMap`, `noise_density`.
- Produces: `FEATURE_NAMES: tuple[str, ...]`; `window_features(x: WindowArrays, nm: NoiseMap | None = None) -> np.ndarray` (`[n, len(FEATURE_NAMES)]`); `BaselineModel(noise_map: NoiseMap | None = None)` implementing `WindowModel` with `sklearn.ensemble.HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, early_stopping=True, random_state=CFG.seed)`; persistence with `joblib`.

Features (over the window unless stated): per band mean and max of the last 10 s for 35–80, 80–150, 150–250, 250–400, 400–650 Hz and VLF 0–40 Hz; tonality (per second, max minus median across LF columns; window mean); spectral flux (mean absolute second-to-second change); elevation peak mean and std (degrees); azimuth peak circular std and |slope| (deg/s, unwrapped linear fit); direction peak strength mean; noise-map density at the mean peak (0 when no map).

- [ ] **Step 1: Write the failing tests**

```python
def test_feature_shape():
    assert window_features(random_windows(n=7)).shape == (7, len(FEATURE_NAMES))

def test_tonality_feature_rises_with_tone():
    i = FEATURE_NAMES.index("tonality")
    assert window_features(windows_with_tone(n=1))[0, i] > window_features(random_windows(n=1))[0, i] + 10

def test_azimuth_slope_feature():
    i = FEATURE_NAMES.index("az_slope_deg_s")
    assert window_features(windows_with_az_ramp(n=1, deg_s=2.0))[0, i] == pytest.approx(2.0, abs=0.3)

def test_baseline_learns_separable_data():
    tr, va, te = separable_window_sets()   # PROP windows carry a tone, NONE do not
    m = BaselineModel(); m.fit(tr, va)
    assert roc_auc_score(te.y, m.predict_proba(te.x)) > 0.9

def test_baseline_save_load(tmp_path):
    tr, va, te = separable_window_sets(); m = BaselineModel(); m.fit(tr, va); m.save(tmp_path / "b")
    assert np.allclose(BaselineModel.load(tmp_path / "b").predict_proba(te.x), m.predict_proba(te.x))
```

- [ ] **Step 2: Run** `uv run pytest tests/test_baseline.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `features.py` and `baseline.py`.
- [ ] **Step 4: Run** `uv run pytest tests/test_baseline.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add window features and gradient-boosting baseline`

---

## Stream N — Evaluation, detector, CNN, CV

### Task 15: Evaluation

**Files:** Create `src/acras/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: passes table, `apparent_geometry`, `interpolate_tracks`, `CFG`.
- Produces:
  - `ScoredSegment` (frozen): `station: str, ts: int64[n], scores: float32[n]` (NaN = not scorable), `sweep: bool[n]`.
  - `Event` (frozen): `station, start_ts, end_ts, peak`; `events_from_scores(seg: ScoredSegment, threshold: float, cfg) -> list[Event]` (seconds ≥ threshold, gaps ≤ `event_merge_s` merged, events shorter than `event_min_s` dropped).
  - `truth_passes(passes: pd.DataFrame, tracks_1s: pd.DataFrame, station: Station, temp_c: float, delta_s: float, cfg) -> pd.DataFrame` — per pass in sound time: `pass_id, cls, arr_start, arr_end` (seconds within the class's outer radius), `min_slant_km, elev_at_min_deg, band ("0-3", "3-6", "6-10", ">10"), core (PROP and min_slant_km ≤ core_km and elev ≥ elev_cutoff_deg)`.
  - `match_events(events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment], cfg) -> pd.DataFrame` — one row per event, `outcome` ∈ {`hit`, `hit_at_range`, `wrong_type`, `untracked`, `false_alarm`}: overlap (± `match_tol_s`) with a core PROP pass → hit; with any other PROP pass → hit_at_range; with JET/HELI → wrong_type; else sweep true on ≥ 50 % of event seconds → untracked; else false_alarm.
  - `summarize(matched: pd.DataFrame, truth: pd.DataFrame, segs: list[ScoredSegment]) -> dict[str, float]` — `recall_core, recall_0_3, recall_3_6, recall_6_10, fa_per_hour` (false alarms / scorable hours), `precision_worst` (hits incl. at-range / all events), `precision_likely` (untracked excluded), `wrong_type_per_hour`, `n_core_passes`, `scored_hours`.
  - `threshold_for_far(segs: list[ScoredSegment], truth: pd.DataFrame, max_fa_per_hour: float, cfg, daytime_only: bool = True) -> float` — candidates = score quantiles 0.50…0.9999 (200 values); returns the smallest with `fa_per_hour ≤ max_fa_per_hour` (falls back to the largest candidate). With `daytime_only`, false alarms and scored hours count only 06:00–22:00 UTC (spec 6.8 "daytime").

- [ ] **Step 1: Write the failing tests**

```python
def test_events_merge_and_min_length():
    seg = segment_from([0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0] + [0] * 10 + [1, 0])
    ev = events_from_scores(seg, 0.5, replace(CFG, event_merge_s=2, event_min_s=3))
    assert [(e.start_ts - seg.ts[0], e.end_ts - seg.ts[0]) for e in ev] == [(1, 9)]

@pytest.mark.parametrize("truth_kind,sweep,outcome", [
    ("prop_core", False, "hit"), ("prop_far", False, "hit_at_range"), ("jet", False, "wrong_type"),
    (None, True, "untracked"), (None, False, "false_alarm")])
def test_outcomes(truth_kind, sweep, outcome):
    ev, truth, segs = scenario(truth_kind, sweep)
    assert match_events(ev, truth, segs, CFG)["outcome"].tolist() == [outcome]

def test_tolerance():
    ev, truth, segs = scenario("prop_core", False, event_shift_s=CFG.match_tol_s + 5)
    assert match_events(ev, truth, segs, CFG)["outcome"].tolist() == ["false_alarm"]

def test_summarize_counts_miss_and_fa_rate():
    s = summarize(*two_core_passes_one_hit_one_fa_over_2h())
    assert s["recall_core"] == 0.5 and s["fa_per_hour"] == 0.5

def test_threshold_for_far():
    segs, truth = one_hour_noise_with_spikes(heights=[0.6, 0.7, 0.8])  # 3 isolated false spikes
    th = threshold_for_far(segs, truth, 1.0, CFG)
    assert 0.7 < th <= 0.8
```

- [ ] **Step 2: Run** `uv run pytest tests/test_evaluate.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `evaluate.py`.
- [ ] **Step 4: Run** `uv run pytest tests/test_evaluate.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add event-based evaluation and threshold selection`

### Task 16: Detector — scoring and `predict()`

**Files:** Create `src/acras/detector.py`, `tests/test_detector.py`

**Interfaces:**
- Consumes: `parse_sonic_payload`, `preprocess`, `sliding_windows`, `sweep_mask`, `NoiseMap`, `WindowModel`, `BaselineModel`, `CnnModel` (Task 17; import lazily so this task can land first), `season_of`, `ScoredSegment`, `CFG`.
- Produces: `ModelBundle` (frozen): `model: WindowModel, kind: Literal["baseline", "cnn"], noise_maps: dict[tuple[str, str], NoiseMap], threshold: float, config: dict`; `save_bundle(b: ModelBundle, path: Path) -> None` (`meta.json` with kind, threshold, config; `model/`; `noise_maps/*.npz`); `load_bundle(path: Path) -> ModelBundle`; `score_sound(b: ModelBundle, block: SoundBlock, chunk_s: int = 3600) -> ScoredSegment`; `predict(sonic_records: dict | list[dict], station: str, model_dir: Path | None = None) -> pd.Series` (index = UTC `DatetimeIndex` of the input seconds, values = probability or NaN; `model_dir` defaults to `<repo>/models/final`).

`score_sound`: preprocess once; score every second whose window is valid, in chunks of `chunk_s` ends (memory); the noise map for the block's (station, season) is passed to the model when it uses one; `sweep` comes from `sweep_mask`.

- [ ] **Step 1: Write the failing tests** (`MeanModel` in `tests/helpers.py`: a `WindowModel` returning the window's mean spec value through a sigmoid)

```python
def test_scores_align_with_seconds(tmp_path):
    b = bundle_with(MeanModel()); seg = score_sound(b, synthetic_block(n=200))
    assert len(seg.ts) == 200 and np.isnan(seg.scores[: CFG.hum_min_history_s]).all()
    assert np.isfinite(seg.scores[CFG.hum_min_history_s + CFG.window_s:]).all()

def test_chunking_does_not_change_scores():
    b = bundle_with(MeanModel()); blk = synthetic_block(n=900)
    assert np.allclose(score_sound(b, blk, chunk_s=100).scores, score_sound(b, blk, chunk_s=3600).scores, equal_nan=True)

def test_predict_short_and_gappy_input(tmp_path):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    one = predict(last_record(1_784_340_000), "ACRAS1-8", tmp_path / "m")
    gappy = predict(historic_payload(1_784_340_000, n=300, drop=[150]), "ACRAS1-8", tmp_path / "m")
    assert one.isna().all() and len(gappy) == 299 and gappy.iloc[150:150 + CFG.window_s].isna().all()

def test_unknown_station_raises(tmp_path):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    with pytest.raises(ValueError, match="station"):
        predict(last_record(0), "NOPE", tmp_path / "m")

def test_bundle_roundtrip(tmp_path):
    b = bundle_with(BaselineModel(), fitted=True); save_bundle(b, tmp_path / "m"); c = load_bundle(tmp_path / "m")
    blk = synthetic_block(n=300)
    assert c.threshold == b.threshold and np.allclose(score_sound(c, blk).scores, score_sound(b, blk).scores, equal_nan=True)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_detector.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `detector.py`.
- [ ] **Step 4: Run** `uv run pytest tests/test_detector.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add detector scoring and predict entry point`

### Task 17: CNN model

**Files:** Create `src/acras/models/cnn.py`, `tests/test_cnn.py`

**Interfaces:**
- Consumes: `WindowArrays`, `WindowSet`, `WindowModel`, `CFG`.
- Produces: `CnnModel(cfg: Config = CFG)` implementing `WindowModel`; `device() -> torch.device` (`mps` if available, else `cpu`).

Architecture (fixed so results are comparable): spectral branch on `spec` as a 1 × W × 163 image — three blocks of Conv2d 3×3 → BatchNorm → ReLU → MaxPool 2, channels `cfg.cnn_channels`, then global average pool; direction branch on `concat(az, el)` as 225 channels × W — Conv1d(225 → 32, kernel 3) → ReLU → global average pool; concatenate → Linear(96 → 32) → ReLU → Linear(32 → 1). Loss `BCEWithLogitsLoss(pos_weight = #neg / #pos)`; Adam `cfg.cnn_lr`; batch `cfg.cnn_batch`; at most `cfg.cnn_max_epochs` epochs, early stopping on validation average precision with patience `cfg.cnn_patience`; `torch.manual_seed(cfg.seed)`. Inputs cast from float16 per batch. Save = `state_dict` + `meta.json`.

- [ ] **Step 1: Write the failing tests**

```python
def test_forward_shape():
    m = CnnModel(); assert m.predict_proba(random_windows(n=5)).shape == (5,)

def test_cnn_learns_separable_data():
    tr, va, te = separable_window_sets(n=400)
    m = CnnModel(replace(CFG, cnn_max_epochs=5)); m.fit(tr, va)
    assert roc_auc_score(te.y, m.predict_proba(te.x)) > 0.9

def test_cnn_save_load(tmp_path):
    tr, va, te = separable_window_sets(n=200)
    m = CnnModel(replace(CFG, cnn_max_epochs=1)); m.fit(tr, va); m.save(tmp_path / "c")
    assert np.allclose(CnnModel.load(tmp_path / "c").predict_proba(te.x), m.predict_proba(te.x), atol=1e-5)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_cnn.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `cnn.py`.
- [ ] **Step 4: Run** `uv run pytest tests/test_cnn.py -v` — Expected: PASS (the learning test should finish in < 60 s on a laptop CPU).
- [ ] **Step 5: Commit** `feat: add small CNN window model`

### Task 18: Cross-validation, transfer checks, final training

**Files:** Create `src/acras/models/cv.py`, `tests/test_cv.py`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `load_windows`, `week_groups`, `fold_split`, `BaselineModel`, `CnnModel`, `build_noise_map`, `preprocess`, `load_sound`, `load_slots`, `load_labels`, `ModelBundle`, `save_bundle`, `score_sound`, `truth_passes`, `events_from_scores`, `match_events`, `summarize`, `threshold_for_far`, `CFG`.
- Produces: `make_model(kind: str, noise_map: NoiseMap | None) -> WindowModel`; `score_slots(b: ModelBundle, slots: list[SoundSlot], cfg) -> list[ScoredSegment]`; `run_cv(kind: str, cfg) -> pd.DataFrame` (one row per fold with `summarize` metrics + `threshold`, then `mean` and `std` rows) → `results/cv_{kind}.csv`; `run_transfer(kind: str, train: Filter, test: Filter, cfg) -> dict` with `Filter(stations: tuple[str, ...], season: str | None)` → `results/transfer_{kind}_{name}.csv`; `train_final(kind: str, cfg) -> Path` (train groups 0–3, threshold on group 4) → `models/final_{kind}/` and copies the better model to `models/final/`.
- CLI: `acras cv --model baseline|cnn`, `acras transfer --model ... --train summer --test winter` (also `--train-station ACRAS1-8 --test-station ACRAS2-8`), `acras train-final --model ...`.

Per fold k: `train, val, test = fold_split(k, n_groups)`; model-input noise maps built from NONE seconds of the **training groups only**; fit on train windows (val windows for early stopping); threshold = `threshold_for_far` on scored **val-group slots** (all kinds); metrics from scored **test-group slots** (all kinds) with truth from `truth_passes`.

- [ ] **Step 1: Write the failing tests** (`tiny_study` fixture writes 10 synthetic weeks of slots, labels and windows into `tmp_path` and returns its config)

```python
def test_cv_has_one_row_per_fold(tiny_study):
    df = run_cv("baseline", tiny_study)
    assert len(df.query("fold != 'mean' and fold != 'std'")) == tiny_study.n_groups and "recall_core" in df

def test_noise_maps_use_training_groups_only(tiny_study, monkeypatch):
    seen = spy(monkeypatch, "acras.models.cv.build_noise_map")
    run_cv("baseline", tiny_study)
    for k, call in enumerate(seen):
        tr, _, _ = fold_split(k, tiny_study.n_groups)
        assert set(call.groups) <= set(tr)

def test_threshold_never_sees_test_group(tiny_study, monkeypatch):
    seen = spy(monkeypatch, "acras.models.cv.threshold_for_far")
    run_cv("baseline", tiny_study)
    for k, call in enumerate(seen):
        assert all(group_of(s) == fold_split(k, tiny_study.n_groups)[1] for s in call.segments)

def test_train_final_writes_bundle(tiny_study):
    p = train_final("baseline", tiny_study)
    assert (p / "meta.json").exists() and load_bundle(p).threshold > 0
```

- [ ] **Step 2: Run** `uv run pytest tests/test_cv.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `cv.py` and the CLI subcommands.
- [ ] **Step 4: Run** `uv run pytest tests/test_cv.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `feat: add week-grouped cross-validation and final training`

---

## Integration

### Task 19: Full data run (each person, own key)

**Files:** none new; outputs under `data/`. Use the DuckDB `query` skill for sanity checks.

- [ ] **Step 1: Download flights and meteo** for every study week and eval day (≈ 2.2 GB transfer, a few hours):
  `uv run acras download-flights --start 2025-08-11 --end 2025-09-01`, `--start 2026-01-12 --end 2026-02-16`, `--start 2026-07-13 --end 2026-07-27`, then one call per eval day; same ranges for `acras download-meteo`.
  Expected: `_done.txt` has 24 lines per day; rerunning prints 0 hours fetched.
- [ ] **Step 2: Passes, quality, slots, sound:** `uv run acras build-passes && uv run acras quality && uv run acras plan-slots && uv run acras download-sound && uv run acras download-eval`.
  Expected: ≈ 8–10 airborne PROP passes within 3 km per day over both stations (`SELECT station, count(*)/70 FROM 'data/interim/passes.parquet' WHERE cls='PROP' AND airborne AND min_slant_km<=3 GROUP BY 1`); sound on disk ≈ 3–4 GB.
- [ ] **Step 3: Calibrate:** `uv run acras calibrate`. Expected: `delta_s` per station within [−4, +1] s and based on ≥ 50 passes; otherwise stop and investigate before labelling.
- [ ] **Step 4: Noise maps and labels:** `uv run acras label && uv run acras noise-maps && uv run acras label` (second pass applies the sweep veto). Expected: PROP seconds > 0 on most days; UNSURE share higher at ACRAS2-8 than ACRAS1-8.
- [ ] **Step 5: Dataset:** `uv run acras build-dataset`. Expected: ≥ 3 000 PROP windows in total; window files ≈ 1–2 GB.
- [ ] **Step 6: Record** the counts from steps 2–5 in `report/data_summary.md` (aggregate numbers only) and commit it: `docs: record dataset summary`.

### Task 20: Final evaluation and report material

**Files:** Create `src/acras/report.py`, `tests/test_report.py`, `report/main.tex`; Modify `src/acras/cli.py`

**Interfaces:**
- Consumes: `run_cv` outputs, `train_final`, `load_bundle`, `score_sound`, `load_sound`, `truth_passes`, `events_from_scores`, `match_events`, `summarize`, `CFG`.
- Produces: `evaluate_days(bundle_path: Path, cfg) -> pd.DataFrame` (one row per station × eval day × day/night with `summarize` metrics) → `results/eval_{kind}.csv`; `unmatched_for_review(bundle_path: Path, cfg, n: int = 50, seed: int = 0) -> pd.DataFrame` (station, start/end UTC of random `untracked` and `false_alarm` events) → `results/manual_check.csv`; `make_figures(cfg) -> list[Path]` (aggregate only: recall vs false alarms per hour for both models, recall by distance band, CV mean ± std table) → `report/figures/`.
- CLI: `acras evaluate-days --model baseline|cnn`, `acras review-list`, `acras figures`.

- [ ] **Step 1: Write the failing tests**

```python
def test_evaluate_days_rows(tiny_study_with_eval):
    df = evaluate_days(train_final("baseline", tiny_study_with_eval), tiny_study_with_eval)
    assert set(df.columns) >= {"station", "day", "period", "recall_core", "fa_per_hour"}
    assert len(df) == len(tiny_study_with_eval.eval_days) * 2 * 2   # stations × day/night

def test_review_list_only_unmatched(tiny_study_with_eval):
    r = unmatched_for_review(train_final("baseline", tiny_study_with_eval), tiny_study_with_eval, n=5)
    assert set(r["outcome"]) <= {"untracked", "false_alarm"} and len(r) <= 5
```

- [ ] **Step 2: Run** `uv run pytest tests/test_report.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `report.py` and the CLI subcommands (day = 06:00–22:00 UTC, night = the rest).
- [ ] **Step 4: Run** `uv run pytest tests/test_report.py -v` — Expected: PASS.
- [ ] **Step 5: Real run:** `uv run acras cv --model baseline && uv run acras cv --model cnn && uv run acras transfer --model cnn --train summer --test winter && uv run acras train-final --model baseline && uv run acras train-final --model cnn && uv run acras evaluate-days --model baseline && uv run acras evaluate-days --model cnn && uv run acras review-list && uv run acras figures`. Expected: CSVs in `results/`, figures in `report/figures/`.
- [ ] **Step 6: Report skeleton** `report/main.tex` (4 pages: introduction, data and labelling, methods, results, discussion and limitations) referencing only `report/figures/` and `results/` tables; build with the `latex-document` skill.
- [ ] **Step 7: Commit** `feat: add final evaluation, review list and report figures` (code, `report/main.tex`, figures — no data files).
