# ACRAS propeller-aircraft detector — design

Date: 2026-11-25 · Deadline: 2026-12-17 (4-page report + code)
Facts marked *(audit)* were verified in the data audit of 2026-11-25
(`spikes/`, outputs in `data/spike/`), on two days of flights
(2026-07-18 summer Saturday, 2026-11-24 winter weekday), 9 aligned passes
and ~470 days of coverage probes.

## 1. Intent

EPFL ML4Science project with IAV Engineering and armasuisse S+T. The ACRAS
stations near Geneva (ACRAS1-8 Sauverny, ACRAS2-8 Tannay) listen passively in
the 0.5–800 Hz band. We build a **detector of propeller aircraft**: for each
second and each station, "is a propeller aircraft audible now?".

Training examples come from moments when ADS-B flight tracking shows a
propeller aircraft near/over a station, paired with the sound the station
recorded then. The detector is then run over **open, continuous time
windows** and compared with ADS-B to measure false alarms, misses and
wrong-type detections.

The deliverable must be usable by IAV: a `predict()` entry point they can
integrate into the ACRAS framework, plus a comparison of a classic ML model
and a deep model.

## 2. Goals, non-goals, anti-goals

**Goals**
- Per-station, per-second propeller-presence probability.
- Labelled dataset built automatically from ADS-B + sound + weather.
- Honest evaluation on continuous stretches, with mistakes split into
  groups (6.9).
- Compare ≥ 1 classic ML model and ≥ 1 neural model.
- Report results per station and per season (summer vs winter).

**Non-goals**
- Classifying every aircraft type (jets/helicopters appear only as "no").
- Drones (no ADS-B ground truth).
- Localisation / triangulation between the two stations.
- Processing raw microphone signals; we use the station's processed
  `sonic-data` (spectra + direction of arrival).
- Real-time serving infrastructure.

**Anti-goals** (failure even if the numbers look good)
- A detector that fires on trucks, trains, lawn mowers, ventilation or
  heating plant. Quiet-only negatives would produce this.
- Scores inflated by leakage (random-second splits, statistics computed on
  test days).
- Data or the API key in git, or data published anywhere (terms of use).

## 3. Constraints and facts

### 3.1 Terms of use and environment
- Credentials are personal; no screenshots or publishing. Repo
  `aaduval/ml-project-2` stays private; `data/` and `.env` gitignored.
- 3 people, laptops (8 GB RAM, ~28 GB free disk on the main laptop), plus the
  team's EPFL SCITAS cluster account for training (R50).
- Data stays out of cloud-synced folders. The repo was moved from the
  iCloud-synced Desktop to `~/Developer/EPFL/ma3/ML/project_2` on
  2026-11-26; `data/` lives in the repo (gitignored), overridable with
  `ACRAS_DATA_DIR`.

### 3.2 API *(audit)*
- `https://acras.iav.ch/api/`, header `X-API-Key: $ACRAS_API_KEY` (from
  `.env`). Never print the key.
- Historic range: `from` / `to` (ISO UTC), `to` exclusive.
  `flight-data/historic`, `sonic-data/historic`: max 1 h per call;
  `meteo-data/historic`: max 1 day.
- Flight/meteo need `zoneId` (Genève `01a0435f-514a-7e54-b78e-51552112e6be`);
  sonic endpoints need `stationName` (`ACRAS1-8`, `ACRAS2-8`).
- **One download at a time per key**: HTTP 429 with `Retry-After`. The
  client is serial and honours `Retry-After`. Three keys (one per person)
  = three parallel downloaders.
- Historic sonic response: `{stream: [{startTime (epoch ms), values}]}`
  per stream — not the record list of `/last`.

### 3.3 Flight data *(audit)*
- 27–38 MB JSON per day for the whole zone.
- Three sources: ADSB_RECEIVER (≈ 1.5 s updates, airborne only), OPENSKY
  (≈ 7 s), AIRPLANESLIVE (≈ 12 s). They duplicate each other (positions
  agree within ~30 m) and repeat stale positions → merge, dedupe on
  (`icao24`, `positionDateTime`).
- `icaoTypeCode` null in 1.7 % of rows; altitude null only on the ground.
- Per day, airborne passes within 3 km: ~9–10 PROP (8–9 above 15°
  elevation), mostly PC12, P28A/B, DH8D, AT75, B190; 170–260 JET (ACRAS2
  is ~1.6 km from the runway-22 approach path); 0–3 HELI.
- ACRAS1 is ~8 km from the airport: 88–206 aircraft/vehicles on the ground
  within 10 km per day.

### 3.4 Sound data *(audit)*
- 1 record per second, 3600/3600 per hour when present, both stations on
  the same time grid.
- Size: ~26 MB JSON per station-hour; ~3.2 MB compressed (int16) →
  ~77 MB per station-day. Whole archive ≈ 70 GB → selective download only.
- Spectrogram values: dB of a single 1-s spectrum (no averaging, ~5.6 dB
  per-bin noise → smooth over time/frequency). Same gain on both stations.
- Useful bands: LF ≈ 35–400 Hz (Sauverny), 35–650 Hz (Tannay); LF cut off
  below 30 Hz; VLF 0–40 Hz.
- Direction arrays: small integers (0–52), scale with loudness, not
  probabilities; azimuth and elevation are two projections of one map.
  **lfAzimuth: bin × 2° = bearing from true north, clockwise (wraps);
  lfElevation: bin × 2° above the horizon (0–88°).** Several peaks per
  second: the arg-max finds an aircraft only when it is the dominant
  source. Azimuth is meaningless above ~60° elevation.
- **VLF direction is unusable:** all zeros at Tannay since 2025-08, nearly
  flat at Sauverny, does not track aircraft.
- Background: Tannay 10–20 dB louder than Sauverny by day. Sauverny has a
  fixed heating-season source (Sep–Apr) at ~240° bearing, ~32° elevation,
  with lines at 139/209/282 Hz, dominating 80 % of night seconds. Hum
  lines change with season and time of day.

### 3.5 Archive gaps *(audit)*
- Missing data = missing records (never padding).
- Tannay multi-day outages: 2025-10-29→11-06, 2025-11-22→23,
  2026-03-01→03-10, 2026-05-08→05-17, 2026-07-08→07-12, 2026-10-02,
  2026-11-06→08.
- Sauverny: short gaps (hours, often at night); whole days missing
  2025-12-01, 2026-10-01.
- Autumn clock change: 01:00–02:00 UTC missing on 2025-10-26 and
  2026-10-25.
- Tannay electrical fault 2026-04 → 06 (fading by 09): +60 dB comb at
  multiples of 50 Hz in 400–800 Hz at night.

### 3.6 Weather *(audit)*
- 25 grid points (5 × 5, ~3.3 km apart), every 15 min; Open-Meteo fields
  (2 m temperature, humidity, pressure, 10 m wind and gusts, clouds,
  precipitation, weather code). Nearest point 1.46 km from each station.
- HTTP-503 records with null content: ~54 % between 2026-07-10 and
  08-07, 5–23 % since → forward-fill.
- Since 2026-10-16 also hourly vertical PROFILE records at the stations
  (not used now).

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Numbered notebooks + helper file | Fastest start; logic duplicated, painful to rerun when the shift changes, weak hand-off to IAV |
| **B** | **Small Python package + one script per stage** | Half a day of setup; clean reruns from any stage; `detector.py` is the IAV entry point |
| C | B + pipeline tool (Snakemake/DVC) | Most reproducible; setup and learning cost not worth it with 22 days left |

**Chosen: B.**

## 5. Structure

```
src/acras_v1/
  api.py             # API client: key from .env, 1 h chunks, serial, 429/Retry-After
  download.py        # flights → passes → sound slots; rolling batches
  quality.py         # per-day/hour checks: gaps, outages, Tannay fault
  aircraft_types.py  # ICAO type designator → PROP / JET / HELI / UNKNOWN
  geometry.py        # slant range, azimuth, elevation, sound delay
  labels.py          # per-second labels per station
  background.py      # per-station/season noise map, hum removal
  dataset.py         # windows, negative sampling, folds
  models/            # baseline + neural model
  evaluate.py        # continuous-stretch scoring and error groups
  detector.py        # predict(): IAV integration entry point
scripts/             # one CLI per stage
notebooks/           # exploration and report figures only
tests/
report/
data/               # raw/, interim/, processed/ — gitignored ($ACRAS_DATA_DIR overrides)
```

Each stage reads the previous stage's files and writes its own, so a change
to the delay or margins reruns only `labels` onward. All tunable numbers
(radii, margins, window length, elevation cut-off, delay offset) live in one
config file.

## 6. Pipeline stages

### 6.1 Download — flights first, sound second, in rolling batches

**Flights (user requirement):** processed batch by batch, so memory stays
small and any time window can be covered.
1. Fetch one batch (1 h).
2. Reduce it right away: merge the three sources and dedupe; keep only
   track points within a **keep radius** of 15 km slant range of either
   station; update the **passes table** (per aircraft and station: start,
   end, closest approach time/distance/elevation, type, class, on-ground).
3. Append to disk, free the raw batch, next hour.
- Aircraft still near a station at a batch end stay "open" and join the
  next batch.
- A progress file records finished batches (resumable).
- Raw flight JSON is not kept.

**Sound:** requested only for the exact slots needed (every pass ± margin,
sampled "no aircraft" slots, evaluation stretches), one slot at a time,
converted to compressed int16 arrays, then freed.

**Meteo:** whole period, day by day, nearest grid point per station.

All downloads are serial per key, honour `Retry-After`, and skip what is
already on disk. Each person downloads with their own key into their own
data directory; the same config gives the same files.

### 6.2 Quality gate (before picking days)
- Hours with < 3600 records are flagged; days inside the outage lists
  (3.5) and the autumn clock-change hour are excluded.
- Tannay fault flag: night 400–800 Hz level above −95 dB.
- The fault period is kept out of training; it may be used as a
  robustness test.

### 6.3 Aircraft type
Map `icaoTypeCode` with the ICAO aircraft-type list (Doc 8643, public,
cached as CSV in the repo). PROP = landplane/amphibian/seaplane with piston,
turboprop or electric engine; JET; HELI; UNKNOWN = missing/unmapped code.
Fallback for missing codes: ADS-B emitter category (A7 rotorcraft → HELI);
otherwise UNKNOWN.

### 6.4 Geometry and sound delay
- Interpolate merged tracks to 1 s; altitude = geometric, else barometric.
- For a sound second *t*, emission time *tₑ* solves
  *t = tₑ + r(tₑ)/c + Δ*, *r* = slant range,
  *c = 331.3·√(1 + T/273.15)* m/s from meteo temperature.
  *(audit)* Δ ≈ −2 s (ACRAS1), −1 s (ACRAS2), ±1–2 s; refit on more passes.
- Predicted azimuth/elevation at *tₑ*, seen from the station.
- **"Audible" flag** per pass: measured LF direction agrees with predicted
  direction (azimuth within 10°, for elevation < 60°) on enough seconds, or,
  overhead (≥ 60°), elevation and LF level agree. Passes never agreeing are
  "not audible".
- *(audit, open)* props read 3–10° higher in elevation than predicted
  (altitude datum?).

### 6.5 Labels (per station, per second)
| Label | Rule |
|---|---|
| PROP | PROP aircraft within core radius, elevation ≥ cut-off, pass audible |
| OTHER | JET or HELI within core radius (and no PROP) |
| NONE | no aircraft within its class's outer radius during window ± margin, and no overhead sweeping source |
| UNSURE | margin band, between core and outer radius, UNKNOWN type, PROP mixed with another aircraft |

Starting values (tune in the study): core radius per class: PROP and JET
5 km, HELI 3 km *(IAV: work on signals within 5 km, beyond that the
signal-to-noise ratio is too poor; jets 5 km, helicopters perhaps 2–3 km;
R43)*; outer radius per class: PROP 7 km, HELI 5 km, JET 10 km, aircraft
on the ground 5 km; elevation cut-off 15°; margin 10 s. *(Earlier audit:
props audible to ~2.6 km, not at ≥ 3.7 km; it set the first 3 km core.
IAV's 5 km guidance supersedes it as the training radius.)* Slot planning
and the delay fit keep the radii they ran with (prop slots 5 km, other
slots and delay fit 3 km), so downloaded sound stays valid. The "audible"
flag (6.4) covers every PROP pass whose 1-s track enters the 5 km core,
and judges each the same way at any distance: 10 agreeing seconds out of
the 90 s centred on closest approach, leaving out seconds whose measured
direction falls in a noise-map cell of a background source (6.6). On
synthetic mute passes with random directions (200 seeds, 1–4.9 km), 1–4 %
pass by chance at 40 and 60 m/s, against 3 % and 28.5 % at 1 km for the
earlier 3 km rule. A fixed background bearing near the aircraft's is
removed only by the noise map, so `calibrate` runs again after
`noise-maps`.

UNSURE seconds are excluded from training. Expect many UNSURE seconds at
ACRAS2 (props on the approach path mixed with jets).

"Overhead sweeping source": LF direction peak above the elevation cut-off,
outside the station's known background directions (6.6), whose azimuth
moves steadily.

### 6.6 Background
- **Noise map** per station **and season**: 2-D histogram (azimuth ×
  elevation) of LF direction peaks over NONE seconds of training days.
  The elevation cut-off alone does not reject Sauverny's heating source
  (~32°), the map does.
- **Hum removal:** subtract each frequency's running median over the past
  ≈ 10 min (past data only). No fixed notches (lines change with season
  and hour).

### 6.7 Dataset and validation
- Window of the W seconds (start 20 s) **ending at** the labelled second
  (no future data; works offline or live).
- Inputs: LF 35–650 Hz spectrogram (smoothed), VLF 0–40 Hz spectrogram,
  LF azimuth and elevation arrays, after the background step. VLF
  direction is not used.
- **No absolute bearing in the model** *(IAV, kickoff Q&A)*: approach
  corridors depend on the wind, so a bearing-aware model would learn the
  site rather than the aircraft. Azimuth reaches a model only as change
  over time: the bearing rate, or arrays rotated so that the window's first
  peak sits at 0°. Elevation is allowed. Windows keep the raw arrays on
  disk; the transform is applied at model input.
- **"No" examples** deliberately dirty: all hours, weekdays/weekends, both
  seasons, plus all JET/HELI passes as hard negatives. Balance set in the
  study.
- **Cross-validation:** 5 folds **grouped by week**, each fold mixing summer
  and winter weeks. Inside each fold, from training weeks only: noise map,
  threshold, class balance. Used for model and setting choices; scores
  reported as mean ± spread.
- **Seasonal check:** train on summer, test on winter (and back).
- **Station check:** train on one station, test on the other.
- **Held-out test:** the continuous evaluation stretches (6.9) never take
  part in cross-validation; used once for the final numbers.
- Expected volume: ~9 usable PROP passes/day → 30 days ≈ 270 passes.

### 6.8 Models
- **Baseline:** gradient boosting on summary features (band energies,
  tonal peaks, Doppler shift of the tonal lines, LF elevation statistics,
  bearing rate and its peak, the "S" sweep, level fluctuation over about
  5 s). Report feature importance: IAV finds about 10 features carry most
  of the information.
- **Neural:** small convolutional network over the window (time ×
  frequency), with bearing-free direction arrays (6.7) as extra input; must
  train on a laptop.
- **Site-free model first.** The headline model sees no site information.
  Each site option (noise-map density at the direction peak, absolute
  bearing, per-station threshold, per-station fine-tuning) is a documented
  switch. Its gain over the site-free model is reported per station.
- **Augmentation:** time-reversed windows (IAV: "causal and non-causal",
  close to doubling the data). Use every PROP second, with overlapping
  windows.
- Per-second score by sliding the window.
- **Operating point:** threshold for at most 1 false alarm per hour
  (daytime), chosen inside each fold. Headline metric: recall at that
  false-alarm rate; full curves reported too.

### 6.9 Evaluation on open windows
- Continuous stretches: ≥ 1 full day per station per season, plus
  night-time stretches, chosen from days passing the quality gate.
- Detections matched to ADS-B passes with a time tolerance (± T s).
- Evaluation truth uses ADS-B geometry only, never the "audible" flag or
  direction data. The flag only cleans training labels.
- Headline recall: PROP passes with closest approach within the PROP core
  radius (5 km) and above the cut-off. A detection on a PROP pass at
  5–10 km is a hit-at-range (not a false alarm, not in headline recall).
  Recall also per distance band (0–3, 3–5, 5–10 km): 0–3 and 3–5 split the
  core, to show any decay with range the audit predicted.
- Outcome groups: (1) hit, (2) miss, (3) wrong type (fires on JET/HELI),
  (4) probable untracked aircraft (no ADS-B, overhead sweeping source),
  (5) false alarm, with likely cause where possible.
- Report worst-case precision (4 counted as false) and likely precision
  (4 excluded), false alarms per hour, per station and season.
- Manual check of ~50 unmatched detections in IAV's frontend.
- Libraries to consider: `sed_scores_eval` / `sed_eval` (event-based
  scoring, false alarms per hour), `pymap3d` (geometry).

### 6.10 Deliverable for IAV
`detector.py` exposes `predict(sonic_records, station) -> per-second
probability`, loading a saved model (noise maps included).
`sonic_records` = `sonic-data` JSON as the API returns it. Python only;
ONNX export only if IAV asks. No dependency on our download cache.

### 6.11 Report and terms of use
The report shows aggregate tables and curves only. Example spectrograms,
noise maps or shared model weights only after IAV says yes.

The report lists the biases the detector could exploit, with how each is
handled *(IAV asked for this list)*:

| Bias | Handling |
|---|---|
| Traffic mix (most aircraft are jets) | metrics per class, never accuracy; true prior on open windows |
| Corridor or wind direction | no absolute bearing (6.7); meteo is not a model input |
| Site noise (Tannay road, Sauverny quiet nights) | per-station metrics; station check |
| Time of day (props fly by day) | no time inputs; false alarms per hour by day and by night |
| Season | weeks paired summer + winter; seasonal check |
| Distance (trained ≤ 5 km) | recall per distance band |
| Label noise (wrong delay, untracked aircraft, ground source in line) | audibility gate, sweep → UNSURE, manual check of false alarms |
| Leakage between overlapping windows | folds grouped by week |
| Aircraft type within PROP | recall per type code (piston vs turboprop) |
| Sensor faults | quality gate |

## 7. Left to the builder
- Library choices (pandas/pyarrow, DuckDB, scikit-learn/LightGBM,
  PyTorch), file formats, CLI style, test granularity.
- Baseline feature list and neural architecture.
- Cache granularity.

## 8. To be decided in the data study
- Δ on more passes, margins, radii, elevation cut-off, window length.
- Elevation bias of props (datum).
- LF band width: 5 Hz now. Raw data is 1 Hz, so 1–2 Hz bands would keep
  more Doppler detail, at the cost of a dataset rebuild only (no download).
- Negative/positive balance.
- Which weeks go into cross-validation and which days into the held-out
  stretches.

## 9. Decided with the user
- Approach B.
- Flights processed in rolling 1 h batches, reduced and freed.
- **Jets and helicopters are "no"** (hard negatives; firing on them is a
  "wrong type" error). Turboprop airliners and small piston planes both
  count as PROP; results also reported separately for the two.
- 3 people, laptops plus the team's EPFL SCITAS cluster account (R50).

## 10. Team split
Each person downloads with their own key. Once `api.py` and `download.py`
exist, three parallel streams: (1) labels + geometry + type mapping,
(2) background + features + baseline model, (3) neural model +
evaluation. Interfaces between stages are file formats, fixed early.
