# ACRAS dataset summary

What data the project uses, where it comes from, what is wrong with it and what the models read. Aggregate numbers only: the data itself, the aircraft
identifiers and the partner documents are not in git. Both approaches use the same two stations (Sauverny ACRAS1-8, Tannay ACRAS2-8) and the same API, but
not the same days, labels or files. The choices cited (R1 to R91) are in the [rulings](../docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md), the experiments in
[`experiment_record.md`](experiment_record.md), the commands in [`docs/runbook.md`](../docs/runbook.md).

**Contents**

- [Part 1. First approach](#part-1-first-approach): 29 study weeks, stretches of sound around flight passes, 79,944 training windows of 20 s
- [Part 2. Second approach](#part-2-second-approach): whole days and whole hours
  - [1. What the API gives](#1-what-the-api-gives)
  - [2. How aircraft are classified](#2-how-aircraft-are-classified)
  - [3. The data build](#3-the-data-build): days, passages, extra hours, aircraft, how far a propeller is heard
  - [4. Preprocessing and inputs](#4-preprocessing-and-inputs)
  - [5. The 37 hand-made features](#5-the-37-hand-made-features)

| | First approach | Second approach |
|---|---|---|
| Sound | stretches around passes, jets, helicopters and quiet moments of 29 study weeks, plus whole validation and held-out days | 60 whole days, then 6,844 hours with a propeller or a helicopter, then 17 whole winter days |
| A propeller counts | within 5 km and at least 15° above the horizon | within 5 km and at least 5° above the horizon |
| Positive examples | 9,993 windows of 20 s | about 8,000 passages per training fold, a new fifth of their seconds at each pass |
| Days never used for a choice | 4 held-out days, read once | 12 test days, scored once |

---

# Part 1. First approach

Data run on one laptop, following `docs/runbook.md` §1 to §5 with 26 study weeks
(13 summer, 13 winter; ruling R35). Aggregate numbers only; no data files are committed. The rulings cited are in
`docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md`.

**Updated for ruling R43 (5 km training radius).** Calibration, labels, noise maps and
training windows were regenerated with core radii of 5 km for PROP and JET and 3 km
for HELI (PROP outer radius 7 km), following the runbook §5 order R43 adds (calibrate, label,
noise-maps, calibrate, label, build-dataset). R43 needed no new sound.

**Updated for ruling R54 (29 study weeks).** Three weeks were added so that every month
has one: 2026-04-13 and 2026-09-14 (winter: season is summer only in May to August) and 2026-05-25
(summer), with val days 2026-04-15, 2026-05-30 and 2026-09-16. Flights, meteo, sound and passes were
downloaded and built on the laptop; calibration, labels, noise maps and training
windows were rebuilt on the SCITAS Kuma cluster (R50), in the R43 order. The tables
below are the 29-week state; the 26-week values are given where they changed. Kuma numbers come
from its snapshots (`artifacts/tables/kuma_r54/snapshots/`).

## Download (runbook §3, §4)

| Item | Value |
|---|---|
| Flights on disk | 285 MB (271 MB for 26 weeks) |
| Meteo on disk | 2.5 MB (2.2 MB) |
| Sound on disk | 13 GB (12 GB) |
| Planned sound slots (all downloaded) | 8,620: prop 1,698.8 h, other 579.1 h, none 798.8 h (7,756 for 26 weeks) |
| Whole-day files (eval, robustness, val) | 72 (36 days x 2 stations, including the replaced val day 2026-05-27) |
| `ERROR` lines in `logs/download.log` | 0 |

The HTTP 429 rate limits all cleared on retry. For the 26 weeks, 188 sound requests came back
empty. Most are ACRAS1-8 from 2025-07-09 to 07-11 and from 2025-07-21 to 07-28, when that station
recorded little or nothing (2025-07-26 is entirely empty). The rest are ACRAS2-8 on 2025-07-21,
2025-11-24, 2026-02-03, 02-05, 02-06 and 2026-07-13. The R54 download (864 new slots, 870 s) had no
failure and 10 empty responses, all ACRAS2-8 from 2026-09-14 13:18 to 09-17 18:35 UTC.

Flight data from the API starts at 2025-06-15 20:00 UTC (a fixed start; the boundary did not move
between probes two hours apart), so no study week lies before it.

## Passes (203 study days)

| Station | All passes | Airborne PROP | PROP within 3 km | per study day | JET/HELI within 3 km |
|---|---|---|---|---|---|
| ACRAS1-8 | 185,542 | 7,126 | 561 | 2.8 | 3,664 |
| ACRAS2-8 | 188,021 | 7,245 | 1,916 | 9.4 | 45,291 |

Close PROP passes over both stations: 12.2 per study day (runbook expectation: 8 to 10). The
passes file holds 390,256 passes, including the eval, robustness and val days outside the study
weeks. Counted again from that file on the 26 old weeks (182 days), the PROP columns are
unchanged (6,311 / 6,411 airborne, 524 / 1,711 within 3 km) and the other columns differ from the
counts of the first data run by at most 27 passes.

## Quality gate (runbook §4, plan Task 19 step 3)

**Gate rule.** Ruling R33 replaces "24 complete hours" with "at least 99 % of the day's seconds
present" (`Config.min_day_coverage`); the fault rule is unchanged. ACRAS1-8 reached 24 complete
hours on none of the 29 whole days scanned before the rule changed (2025-06 to 2026-08): every day has 2 to
5 dropouts of 2 to 6 minutes (99.4 to 99.9 % of seconds present).

**Eval days** (ruling R34):

| Day | Outcome |
|---|---|
| 2025-12-16, 2026-02-21 | kept |
| 2026-07-29, 2026-08-01 | moved to `robustness_days` (ACRAS2-8 Tannay fault) |
| 2025-07-02, 2025-07-19 | new summer eval days: ACRAS1-8 99.4 % and 99.9 %, ACRAS2-8 100 %, no fault |

**Val days.** One per study week (29). None of the 26-week ones could be replaced: a slot
pre-screen of every day in the failing weeks found no day that could pass at both stations. For
R54, the May Wednesday 2026-05-27 failed at both stations (ACRAS1-8 91.8 %, ACRAS2-8 fault) and was
replaced by Saturday 2026-05-30, which also fails at both; it is kept, as R35 kept the others.
`acras quality` exits 1 listing exactly these 18 val station-days (14 before R54):

| Station | Days | Reason |
|---|---|---|
| ACRAS1-8 | 2025-06-18, 2025-06-25 | fault (narrowband tones, see below) |
| ACRAS1-8 | 2025-07-23, 2025-07-30, 2025-08-09, 2025-08-13, 2025-08-23, 2025-08-27, 2026-07-18, 2026-07-22 | coverage 33 to 97 % |
| ACRAS1-8 | 2026-05-30 (R54) | coverage 91.1 % |
| ACRAS2-8 | 2025-06-25, 2026-07-22, 2026-08-05, 2026-08-12 | fault |
| ACRAS2-8 | 2026-04-15, 2026-05-30 (R54) | fault |
| ACRAS2-8 | 2026-09-16 (R54) | coverage 95.1 % |

**Study station-days dropped by `select_days`** (fault): 14 at ACRAS1-8 (all of 2025-06-16 to
06-29) and 49 at ACRAS2-8: 34 in the 26 weeks (5 in 2025-06, 3 in 2025-08, 3 in 2025-12, 1 in
2026-03, 8 in 2026-07, and all 14 days of the 2026-08 weeks) and 15 in the R54 weeks (6 of 7 days
in April, all 7 in May, 2026-09-18 and 09-20 in September). Labelled station-days: 189 at ACRAS1-8
(168 before R54), 154 at ACRAS2-8 (148).

**Fault findings.**
- ACRAS1-8 in June 2025 carries narrowband tones at 405 to 460 Hz near −60 dB, day and night, with
  the 400–800 Hz floor raised to about −94 dB (−108 dB on a clean day). This is not the Tannay
  50 Hz comb, but the fault flag is right to drop these days.
- ACRAS2-8 is flagged on every day of 2026-08-03 to 08-16, so the Tannay fault lasts into August
  2026. The two August 2026 weeks contribute ACRAS1-8 windows only.
- ACRAS2-8 is also flagged on 6 of 7 days of the April 2026 week and on every day of the May 2026
  week, so the R54 spring weeks add almost only ACRAS1-8 data.
- ACRAS2-8 flags on 2025-12-24, 2025-12-31 and 2026-03-18 are borderline (energy at the 400 Hz band
  edge, night floor near the −95 dB threshold): possibly early Tannay onset or weather.

## Calibration (`data/interim/calibration.json`)

| Station | `delta_s` | `n_passes` | `fallback` |
|---|---|---|---|
| ACRAS1-8 | -1.0 s | 2,853 (2,650 for 26 weeks) | false |
| ACRAS2-8 | -1.0 s | 22,246 (21,449) | false |

ACRAS1-8 moved from its configured prior of -2.0 s. The delay fit uses passes within 3 km
(`calib_km`) and gave the same values under R43 and again under R54. The audibility check covers
every PROP pass reaching the 5 km core, on a fixed 90 s window around closest approach with
noise-map background seconds ignored: 1,703 passes are flagged inaudible (ACRAS1-8 1,427,
ACRAS2-8 276), against 1,533 for 26 weeks and 246 under the old 3 km check. On the 26 old weeks
the count moved by 3 (1,274 and 262 against 1,272 and 261).

## Labels (seconds, after the second `label` pass)

| Station | 0 none | 1 propeller | 2 jet/heli | 3 unsure |
|---|---|---|---|---|
| ACRAS1-8 | 7,654,597 (46.9 %) | 13,821 (0.1 %) | 2,006,595 (12.3 %) | 6,654,587 (40.8 %) |
| ACRAS2-8 | 6,201,072 (46.6 %) | 37,970 (0.3 %) | 3,024,171 (22.7 %) | 4,042,387 (30.4 %) |

For 26 weeks the propeller seconds were 12,232 and 35,957. R54 changed every class of the old
weeks by less than 0.2 % (one station-week moved more than 5 %: ACRAS2-8 2025-12-08, propeller
450 to 391 s) and the new weeks add 1,589 and 2,072 propeller seconds (+7.6 % in all). Under the
3 km core (before R43) the propeller seconds were 3,396 and 16,674 and the jet/heli seconds 31,682
and 1,161,418: the 5 km core turns most of the former 3 to 5 km "unsure" seconds into propeller or
jet/heli seconds.

## Noise maps

Four maps (2 stations x summer/winter), from 718,355 to 1,326,335 background seconds each
(ACRAS1-8 summer 929,249, winter 1,326,335; ACRAS2-8 summer 718,355, winter 1,091,141). For
26 weeks: 718,610 to 1,154,580.

## Training windows (`data/processed/windows`)

| Station | 0 none | 1 propeller | 2 jet/heli | Total |
|---|---|---|---|---|
| ACRAS1-8 | 12,745 | 2,549 | 5,098 | 20,392 |
| ACRAS2-8 | 37,220 | 7,444 | 14,888 | 59,552 |
| Both | 49,965 | 9,993 | 19,986 | 79,944 |

9,993 propeller windows (9,341 for 26 weeks, 3,932 under the 3 km core) meet the 3,000 target. None
is 5.0 x propeller and jet/heli 2.0 x propeller at both stations. 53 station-week files (the five
station-weeks with every day faulty have none: ACRAS1-8 2025-06-16 and 06-23, ACRAS2-8 2026-05-25,
08-03 and 08-10) take 1.2 GB on Kuma. For the 26-week build, no window had a non-finite feature, a
duplicate timestamp, or a time on an eval or robustness day.

Propeller windows per cross-validation group (`n_groups` = 5, spec 6.7; within each season the
study weeks go round-robin by date to the groups, ruling R38, so adding three weeks moved some old
weeks to another group):

| Group | Weeks | ACRAS1-8 | ACRAS2-8 | Both |
|---|---|---|---|---|
| 0 | 2025-06-16, 2025-08-04, 2025-10-13, 2025-12-29, 2026-02-02, 2026-07-13 | 594 | 1,974 | 2,568 |
| 1 | 2025-06-23, 2025-08-11, 2025-11-10, 2026-01-05, 2026-02-09, 2026-07-20 | 433 | 1,632 | 2,065 |
| 2 | 2025-07-07, 2025-08-18, 2025-11-24, 2026-01-12, 2026-03-16, 2026-08-03 | 682 | 1,882 | 2,564 |
| 3 | 2025-07-21, 2025-08-25, 2025-12-08, 2026-01-19, 2026-04-13, 2026-08-10 | 406 | 634 | 1,040 |
| 4 | 2025-07-28, 2025-12-22, 2026-01-26, 2026-05-25, 2026-09-14 | 434 | 1,322 | 1,756 |

## Deviations from the runbook's expected values

1. **Unsure share higher at ACRAS1-8 (40.8 %) than at ACRAS2-8 (30.4 %)**, the reverse of the
   expectation (52.5 % and 43.8 % under the 3 km core). Both stations have an aircraft inside its
   class's outer radius about half the time. At ACRAS1-8 jets more often stay 5 to 10 km away and
   become unsure. This is station geometry, not a labelling fault.
2. **Uneven cross-validation groups**: 1,040 to 2,568 propeller windows per group (796 to 2,858 for
   26 weeks). Group 3 is the thinnest because ACRAS2-8 lost fault days in 2025-08-25 and the April
   and August 2026 weeks, and ACRAS1-8 was largely silent in late July 2025; ACRAS1-8 contributes
   406 to 682 per group, so per-station fold metrics have wide intervals. Each threshold
   (validation) group holds 6 to 10 usable val station-days (40 in all).
3. **Window files 1.2 GB** (1.1 GB for 26 weeks, 466 MB under the 3 km core), inside the expected
   1 to 2 GB.
4. **ACRAS2-8 2026-07-13 sound came back empty**, the day after the listed outage 2026-07-08 to
   2026-07-12, which suggests the outage ran through 2026-07-13 (`outage_days` in
   `src/acras/config.py`).

---

# Part 2. Second approach

Code: [`src/acras_v2/`](../src/acras_v2/).

## 1. What the API gives

Read once with a script (`scripts/analysis/v2/api_first_look.py`, one subcommand per step) before any download. Sequential requests only. About 1,260 HTTP requests (975 for the daily coverage probe, 264 for the flight sample, 74 of them refused by the rate limit and done again) and
3 WebSocket connections. Test hour: Saturday 2026-09-19, 12:00 to 13:00 UTC. Flight sample: the 7 days of the table below.

- **SONIC data is clean and in dB:** 3600 of 3600 seconds at both stations in the test hour, all six blocks, integer values from about −190 to +17.
- **Flight data is restricted to the "Genève" zone box.** Its edge is 8.1 km from each station on one side. The far radius was therefore set to 8 km first
  (R64), then back to 10 km (R68): the blind side exists at any radius, and 8 km only turned propellers at 8 to 10 km on the three visible sides into negatives.
- **Propeller passages are frequent enough:** about 9 to 12 per station and day within 5 km in the sample, half of them Pilatus PC-12 turboprops on Geneva
  approaches, plus pistons on summer weekends. The numbers for the whole period are in section 3.
- **Download time is not the limit:** about 2 min per day of SONIC for both stations. Frame storage and training time are.
- **Vertical weather profiles exist only since 2026-10-07,** so vertical gradients are missing for most days. Weather is not an input of the models (R71).
- **About 93% of the aircraft passages are jets:** 230 to 300 aircraft passages per station-day within 5 km, so jets as negatives come for free.

### Access and authentication

- **REST:** header `X-API-Key: <key>` (security scheme of the OpenAPI spec). The same personal key works for REST
  and the WebSocket.
- **Swagger page and spec** (`/q/swagger-ui`, `/q/openapi`): 401 with the key; they need the web login. The spec
  was saved by hand (OpenAPI 3.1, API version 2026.10.1).
- **`/api/station` does not exist for us** (403 with or without key); the registry is `/api/station-registry`.
- **Rate limit:** HTTP 429 `"At most 60 requests per minute."` A client pacing at one call per 1.1 s never hit it.
- **Concurrency (found during the bulk download):** two downloads at once got 429 replies even at
  a few requests per minute in total; a single sequential client never did. Treat the API as one request at a
  time per user (R67).
- **REST responses are not compressed** even with `Accept-Encoding: gzip`; the JSON compresses about 7× (SONIC)
  to 30× (flights).
- **WebSocket** `wss://acras.iav.ch/api/live` with the same header: WELCOME in 0.3 s.

### Endpoints (from the spec)

| Endpoint | Parameters | Max range |
|---|---|---|
| `/api/sonic-data/historic` | `from`, `to` (UTC), `stationName` | 1 hour |
| `/api/flight-data/historic` | `from`, `to`, `zoneId` (required) | 1 hour |
| `/api/meteo-data/historic` | `from`, `to`, `zoneId` | 1 day |
| `/api/station-registry`, `/api/zones`, `/api/database-stats` | none | |

Windows are `[from, to)`: one hour of SONIC gives exactly 3600 entries. The `*/last` endpoints are deprecated in
favour of the WebSocket. `/api/sonic-raw-signal/historic` (WAV) exists; it was used later for short clips
only (entry 41, R91).

### Stations and zone

- Two stations: **ACRAS1-8** (Sauverny, id 100000000, altitude 461 m) and **ACRAS2-8** (Tannay, id 100000050,
  altitude 390 m), 8 microphones, 1600 Hz. Precise coordinates come from `/api/station-registry` at run time.
- **The stations are 3.75 km apart**, so their 5 km detection spheres overlap heavily: most passages count at both.
- One zone, "Genève": a box of about 20 × 20 km. Distance from each station to the box edges:

| Station | West | East | South | North |
|---|---|---|---|---|
| ACRAS1-8 | **8.1 km** | 11.9 km | 10.1 km | 10.0 km |
| ACRAS2-8 | 11.9 km | **8.1 km** | 10.0 km | 10.0 km |

- Geneva airport is about 8 km from Sauverny and 9.6 km from Tannay (airport reference point, approximate).

### SONIC data (test hour, both stations)

- **Complete:** 3600 of 3600 seconds per station, no duplicates, no null band or array, timestamps on whole
  seconds.
- **Shapes as documented:** LF spectrogram 801, VLF spectrogram 200, azimuth 180 (2° bins), elevation 45 (2° bins).
- **Values are integers, consistent with dB** (negative values, 1 dB steps). Reference not documented.

| Array | ACRAS1-8 (p1 / median / p99) | ACRAS2-8 (p1 / median / p99) |
|---|---|---|
| LF spectrogram | −161 / −100 / −43 | −139 / −79 / −16 |
| VLF spectrogram | −94 / −74 / −45 | −94 / −50 / −18 |
| LF azimuth, elevation | 0 / 3 / 11, 0 / 1 / 14 | 0 / 2 / 24, 0 / 8 / 31 |
| VLF azimuth, elevation | 0 / 2 / 12, 0 / 3 / 17 | **all zero** |

- **Tannay is about 20 dB louder** than Sauverny in LF (median) and its per-second level varies much more (rail and
  road noise, as expected).
- **LF bin k is most likely k Hz** (0 to 800 Hz at 1 Hz): 801 bins is what a 1600-point FFT of one second at
  1600 Hz gives, and bins 0 to about 35 show the skirt of a high-pass filter (median −170 dB rising to −75 dB).
  Inference, not confirmed by IAV; the documentation only says "801 bins (40 to 800 Hz)". VLF: 200 bins over
  0 to 40 Hz, so 0.2 Hz per bin.
- **Tannay VLF azimuth and elevation are all zero** for the whole hour (Sauverny's are filled), and on every day of
  the coverage probe. Probably intentional (the Tannay array is small for wavelengths of 8 m and more), not
  confirmed.
- DOA correlogram values are small integers (0 to 44); unit not documented.
- **REST and WebSocket SONIC values are identical** for all 3600 seconds compared. REST groups them as six arrays of
  `{startTime (epoch ms), values}`, one entry per second; the WebSocket sends one message per second and station.

### Flight data

- **Restricted to the zone box.** A replay without `zoneId` is refused: "FLIGHTS requires a zoneId for a user
  restricted to zones". All positions received lie inside the box.
- **Type codes almost always present:** 100% of the aircraft in the test hour; about 1 to 4 passages per station and
  day within 5 km have no type (about 1%). The emitter category is filled for only 6 to 7% of states, which
  is why aircraft are classified by their ICAO type designator (section 2).
- **Sources change over time** in the 7 sample days: AIRPLANESLIVE only (2025-08 to 2026-04), AIRPLANESLIVE and
  OPENSKY (2026-06), OPENSKY only (2026-09), OPENSKY plus local receivers (`ADSB_RECEIVER`, half the records,
  2026-12, one of them at Sauverny).
- **Position update interval near Sauverny (airborne, within 8 km), median:** 1 s (AIRPLANESLIVE, 2025), 12 s
  (AIRPLANESLIVE, 2026), 6 to 10 s (OPENSKY), 2 s (local receivers). Records per day vary from 20,000 to 274,000
  accordingly. The labels interpolate between positions.
- **Many records are aircraft on the ground** at Geneva airport, inside the box: 47% of the replay states and 62% of
  the REST rows in the test hour.
- REST flight rows are raw source polls: about half repeat a position already sent (`positionDateTime` unchanged).
  The WebSocket replay de-duplicates them.

**Passages in the 7 sample days** (airborne, de-duplicated positions, slant range with GNSS altitude or else
barometric altitude; type classified by hand):

| Day | Sources | ACRAS1-8 < 5 km: all / propeller | ACRAS2-8 < 5 km: all / propeller |
|---|---|---|---|
| Sat 2025-08-16 | AIRPLANESLIVE | 253 / 8 | 223 / 6 |
| Wed 2025-10-15 | AIRPLANESLIVE | 259 / 23 | 233 / 16 |
| Sat 2026-01-17 | AIRPLANESLIVE | 303 / 6 | 296 / 4 |
| Wed 2026-04-22 | AIRPLANESLIVE | 229 / 13 | 210 / 11 |
| Sat 2026-06-13 | both | 244 / 21 | 234 / 12 |
| Sat 2026-09-19 | OPENSKY | 233 / 7 | 206 / 7 |
| Sat 2026-12-05 | OPENSKY, receivers | 249 / 8 | 217 / 5 |
| **Mean per day** | | **253 / 12.3** | **231 / 8.7** |

- **About 93% of passages are jets** (Geneva approaches and departures), about 1% helicopters.
- **Propeller passages:** 86 at ACRAS1-8 and 61 at ACRAS2-8 over 7 days. Types: Pilatus PC-12 (about half),
  regional turboprops (DH8D, AT72, AT76), TBM, King Air, and pistons (PA-18, PA-28 family, PA-32, SR22, Bonanza,
  Mooney, SF.260, CAP 10, WT-9), the pistons mostly on the June Saturday.
- **Median propeller passage duration** within 5 km: 60 to 130 s depending on the day. Minimum height above the
  station during these passages: about 80 m (pistons) to 300 to 700 m (PC-12 on approach).
- Positive frames are therefore about 1% of a station-day, before don't-care.

### Meteo

- **Grid** (`kind: GRID`): 25 points every 15 min over the zone, stored as the raw Open-Meteo "current" reply.
  Filled: temperature, humidity, apparent temperature, precipitation, rain, showers, snowfall, weather code,
  pressures, wind speed, direction and gusts at 10 m, total cloud cover. Low, mid and high cloud cover are never
  filled. **7% (2026-09-19) to 13% (2026-12-06) of the fetches failed** (`success: false`, HTTP 503), so some
  15-min points are missing.
- **Profiles** (`kind: PROFILE`): one per station and hour, with temperature and wind at 80, 120 and 180 m above
  ground and on 13 pressure levels (1000 to 200 hPa), 3 hourly values each. **Present only since 2026-10-07**
  (about 10:00 UTC; binary search over days).
- The WebSocket replay gives the same grid (as `METEO`) and no `METEO_PROFILE` before that date.

### Coverage

A 10 s SONIC window at 12:00 UTC on every day from 2025-08-08 to 2026-12-07 (487 days), per station: 974 REST
calls, all HTTP 200, median 0.2 to 0.3 s each.

| Station | Days with data at noon | Longest gaps |
|---|---|---|
| ACRAS1-8 (Sauverny) | **472 of 487 (97%)** | 15 isolated days, never two in a row |
| ACRAS2-8 (Tannay) | **441 of 487 (91%)** | 10 days (2026-03-01 to 03-10 and 2026-05-08 to 05-17), 9 days (2025-10-29 to 11-06), 5 days (2026-07-08 to 07-12) |

- When a station answers, all six arrays have the same number of seconds (no partial replies seen).
- **Tannay's VLF azimuth and elevation are zero on every day probed**, so this is systematic, not a one-hour glitch.
- Median LF level at noon: Sauverny stable between −101 and −99 dB all year; Tannay between −94 and −72 dB
  depending on the month (much noisier, as expected).
- A noon sample cannot see outages shorter than a day; the real uptime of the chosen days is in section 3.

### Speed and volume

Measured from one laptop; single measurements, so treat them as orders of magnitude.

| Data | Call | Time | Size per call (JSON) | Compressed (gz) |
|---|---|---|---|---|
| SONIC, REST | 1 station-hour | 2.7 s | 25.7 MB | 3.7 MB |
| Flights, REST | 1 hour | 0.3 to 1.5 s | 0.6 to 8 MB (average, depends on the period) | about 30× smaller |
| Meteo, REST | 1 day | 0.6 to 0.7 s | 3.5 MB | 0.2 MB |
| Everything, WebSocket replay | 600 s, both stations | 9 s after a short burst | 6.6 MB | 1.3 MB |

**SONIC for N days, both stations** (REST, at the measured 2.7 s per station-hour; frame arrays as int16):

| Days | Download time | Transferred | Raw cache (gz) | Frame arrays |
|---|---|---|---|---|
| 20 | 43 min | 25 GB | 3.6 GB | 10 GB |
| 40 | 1.4 h | 49 GB | 7.1 GB | 20 GB |
| 60 | 2.1 h | 74 GB | 11 GB | 30 GB |
| 100 | 3.6 h | 123 GB | 18 GB | 50 GB |

- The rate limit does not bind for SONIC (one call already takes 2.7 s). The volume transferred is about 7× larger
  than needed because the server does not compress.
- **Flights for the whole period** (488 days × 24 calls = 11,700 calls): at least 3.3 h because of the rate limit,
  about 1 GB compressed.
- **Meteo for the whole period:** 488 calls, about 9 min.
- **WebSocket replay:** about 22 min per day for both stations. Not a download path.

### What was assumed, and what was found

| Assumption | Result |
|---|---|
| SONIC values in dB | **Held** (integers, negative, 1 dB steps). Reference unknown. |
| Six blocks per second present | **Held**, except Tannay VLF azimuth and elevation, which are all zero. |
| LF band is 40 to 800 Hz in 801 bins | **Likely wrong reading**: 0 to 800 Hz at 1 Hz, bins below about 40 Hz filtered. |
| Type codes available for most aircraft | **Held**, better than expected (about 99%). |
| ADS-B coverage allows a 10 km far radius | **Broke**: flights only inside the zone box, edge at 8.1 km. 10 km is kept all the same, with one blind side (R68). |
| ADS-B coverage is stable over the period | **Broke**: three source regimes, update interval from 1 to 12 s. |
| Data since August 2025 | **Held**: first record 2025-08-07 22:00 UTC. Up at noon on 97% of days (Sauverny) and 91% (Tannay, gaps up to 10 days). |
| Enough propeller passages within 5 km | **Held** in the sample: about 9 to 12 per station-day. |
| Download is the bottleneck (overnight SONIC) | **Broke**, in our favour: about 2 min per day. |
| Vertical meteo profiles available | **Broke** for most days: only since 2026-10-07. |
| REST authentication method | `X-API-Key` header, same personal key as the WebSocket. |

### Not known

1. **Flights beyond the zone box:** our account does not see them.
2. **LF spectrogram:** whether bin k is exactly k Hz, the dB reference, and the unit of the DOA correlograms.
3. **Tannay VLF azimuth and elevation:** zero on every day since August 2025, on purpose or not.
4. **Meteo profiles:** whether any exist before 2026-10-07.
5. **Flight sources:** the exact dates when the source went from AIRPLANESLIVE to OPENSKY (around mid-2026) and the update interval
   from 1 s to 12 s, and the known gaps.

### Not verified

- **The propeller classification of the sample is by hand** from the ICAO type designators, not from Doc 8643. Two
  rare codes (GA7C, VTOR) were left unclassified.
- **The LF bin mapping and the dB reference** are inferences from the data, not confirmed by IAV.
- **Speeds are single measurements** from one laptop and network.
- **Altitudes:** barometric altitude is a pressure altitude, off by up to a few hundred metres; slant ranges near
  5 km are approximate.
- **Audibility:** a propeller passage in ADS-B does not prove that the station heard it. See "Audibility vs distance" in section 3.

## 2. How aircraft are classified

The flight data gives, per aircraft, its ICAO 24-bit address (`icao24`), an ICAO type designator (`icaoTypeCode`, may be null) and an ADS-B emitter category
(`category`, may be null). The question is whether it is a propeller aircraft, a jet or a helicopter. The sources below were downloaded and read for this;
the claims were checked against the files, not again by hand.

- Propulsion is given by the **ICAO Doc 8643 description code** of the type designator, e.g. `L1P` = landplane,
  1 engine, piston. The ADS-B emitter category does **not** encode propulsion.
- Missing type designators can be filled from the aircraft address with the **OpenSky aircraft database**
  (84% of its aircraft have a type code).
- The licences forbid redistribution: the tables are downloaded by script and never committed.

### ICAO Doc 8643 (aircraft type designators)

- The public search page
  (https://www.icao.int/sites/default/files/publications/Doc8643/SiteAssets/designators.html) loads its table with a
  POST to `https://doc8643.icao.int/External/AircraftTypes`, which returns JSON without login (about 1.6 MB).
  This endpoint is not documented as a public API and may change: keep a dated local copy.
- Fields: `ModelFullName`, `Description` (e.g. `L2J`), `WTC`, `WTG`, `Designator`, `ManufacturerCode`,
  `ShowInPart3Only`, `AircraftDescription`, `EngineCount`, `EngineType`.
- Description code = class letter + engine count + engine letter:
  - Class: L landplane, S seaplane, A amphibian, H helicopter, G gyrocopter, T tiltrotor.
  - Engine: P piston, T turboprop/turboshaft, J jet, E electric, R rocket.
- 7,262 rows, 2,615 distinct designators; no designator has two different descriptions.
  Examples: PC12 = L1T, AT76 = L2T, C172 = L1P, R44 = H1P.
- Special designators (ZZZZ, GLID, BALL, UHEL) are not in this endpoint.
- Release information: POST `https://doc8643.icao.int/External/Stats`. Release read here: the update of November 2026.
- OpenSky mirrors a CSV copy (dated Nov 2024):
  https://s3.opensky-network.org/data-samples/metadata/doc8643AircraftTypes.csv
- **Licence** (https://www.icao.int/terms-and-conditions): download for "personal, non-commercial use, without any
  right to resell or redistribute them or to compile or create derivative works therefrom"; all rights reserved.

### OpenSky aircraft database (address → type)

- File listing: https://s3.opensky-network.org/data-samples?list-type=2&prefix=metadata/
- The daily `aircraftDatabase.csv` (last modified Nov 2024) is described as incomplete in its README; the monthly
  `aircraft-database-complete-YYYY-MM.csv` files are complete, latest 2025-08.
- In the complete files the quote character is a single quote; the ICAO description column is `icaoAircraftClass`
  (named `icaoaircrafttype` in the old daily file). Both also have `typecode` and `categoryDescription`.
- 2025-08 file: 616,675 aircraft; `typecode` filled for 515,399 (84%), `icaoAircraftClass` for 429,278 (70%),
  `categoryDescription` for 33,142 (5%).
- **Licence** (https://opensky-network.org/about/terms-of-use): non-profit research and education only. Cite
  Schäfer et al., "Bringing up OpenSky: A large-scale ADS-B sensor network for research", IPSN 2014.

### Other databases (not used)

- **tar1090-db** (https://github.com/wiedehopf/tar1090-db): per-aircraft CSV (address, registration, type code,
  ...), about 650,000 rows; built from the Mictronics and ADS-B Exchange databases; no licence file.
- **Mictronics readsb-protobuf** types file: type data taken from ICAO Doc 8643; code GPL-3.0, data licence not
  found.
- **ADS-B Exchange** `basic-ac-db.json.gz` (https://www.adsbexchange.com/data-products/sample-data/): includes the
  description code (`short_type`), but its terms forbid redistribution and the file contains private owners' names.
  Rejected for both reasons.

### ADS-B emitter categories

DO-260B (the defining standard) is paywalled. Best public source: MIT Lincoln Laboratory report ATC-334 (2007),
Table 6-5 (https://www.ll.mit.edu/sites/default/files/publication/doc/2018-12/Grappel_2007_ATC-334_WW-15318.pdf),
consistent with FAA AC 20-165B, Table 1
(https://www.faa.gov/documentlibrary/media/advisory_circular/ac_20-165b.pdf).

| Set | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| A | no info | light | medium | heavy | high vortex | very heavy | high performance | **rotorcraft** |
| B | no info | glider | lighter-than-air | parachutist | ultralight / hang glider | reserved | **UAV** | spacecraft |
| C | no info | emergency vehicle | service vehicle | fixed obstruction | cluster obstacle | line obstacle | reserved | reserved |

Weight limits between light, medium, heavy and very heavy: 15,500 / 75,000 / 300,000 lb (OpenSky REST docs,
https://openskynetwork.github.io/opensky-api/rest.html, and the FAA table).

### What the code does

- **Propeller aircraft** = description class L, S or A with engine letter P, T or E (see the [Terms](../README.md#terms)).
- A1 to A6 are weight or performance classes: a Pilatus PC-12 and a Cessna 172 both broadcast A1. Only A7
  (rotorcraft) and B6 (UAV) say what kind of aircraft it is.
- **Order of the search** (`src/acras_v2/aircraft_types.py`): the type code sent by the aircraft, read in Doc 8643; if there is none, or if Doc 8643 does not
  know it, the OpenSky database by address (R68). Gyrocopters (G...) and tiltrotors (T...) stay unknown. An aircraft of unknown type makes its seconds
  don't-care.
- `acras-v2 download tables` fetches both tables into the git-ignored data folder; the report cites both.

## 3. The data build

Days from 2025-08-08 on. The feasibility, the day tables, the audit and the audibility tables were written by `acras-v2 report`; aggregate numbers only.

### Feasibility over the whole period

Days with flight data: 487, of which 487 with all 24 hours.

| station | passages/day mean | median | p10 | p90 | days with 0 | piston share % | positive % | don't-care % |
|---|---|---|---|---|---|---|---|---|
| ACRAS1-8 | 14.8 | 15.0 | 7.0 | 22.0 | 1 | 20.7 | 1.4 | 4.4 |
| ACRAS2-8 | 13.1 | 13.0 | 6.0 | 20.0 | 1 | 15.1 | 1.7 | 4.1 |

Per season (both stations together):

| season | passages/day (both stations) | piston | turboprop |
|---|---|---|---|
| DJF | 24.4 | 2.8 | 21.6 |
| MAM | 26.9 | 4.4 | 22.5 |
| JJA | 31.1 | 9.4 | 21.7 |
| SON | 28.1 | 3.8 | 24.4 |

Per flight-source period:

| source_regime | n_passages mean | n_passages count | n_passages_piston mean | n_passages_piston count |
|---|---|---|---|---|
| airplaneslive | 27.1 | 291 | 4.3 | 291 |
| mixed | 34.4 | 79 | 11.6 | 79 |
| none | 0.0 | 1 | 0.0 | 1 |
| opensky | 25.9 | 80 | 3.2 | 80 |
| receivers | 24.6 | 36 | 1.4 | 36 |

Don't-care frames: 4.22% of all frames; of these, 1.0% only because of aircraft of unknown type, 31.2% only because of track ends. Negative frames that would be don't-care if objects on the ground counted: 4.32% of all frames.

### The 60 days chosen first

The roles are those of the first choice. Since then, the 4 training days next to a test day left the training (R75) and 17 winter days joined the validation
folds (R84), which makes 61 scored validation days.

Rule (R64, D2): 60 days = 12 test + 48 training.
- Test days: 3 random candidate days per season, fixed seed, not enriched.
- Training days: 12 per season among the remaining candidates: 5 richest in propeller passages (pistons count
  triple), 4 with the worst weather, 3 random weekdays (typical rail and road noise at Tannay).
- Candidate day: flight data for all 24 hours, meteo present, SONIC present at both stations in the noon probe.

| day | weekday | role | fold | season | condition | flight source | propeller passages (1-8 / 2-8) | piston |
|---|---|---|---|---|---|---|---|---|
| 2025-08-16 | Sat | test (random) |  | JJA | wind | airplaneslive | 8 / 6 | 1 |
| 2025-08-27 | Wed | test (random) |  | JJA | storm | airplaneslive | 16 / 16 | 6 |
| 2025-10-13 | Mon | test (random) |  | SON | calm | airplaneslive | 16 / 16 | 6 |
| 2025-11-10 | Mon | test (random) |  | SON | calm | airplaneslive | 12 / 9 | 3 |
| 2025-11-29 | Sat | test (random) |  | SON | rain | airplaneslive | 9 / 8 | 4 |
| 2026-01-08 | Thu | test (random) |  | DJF | rain | airplaneslive | 9 / 8 | 0 |
| 2026-02-25 | Wed | test (random) |  | DJF | calm | airplaneslive | 19 / 14 | 8 |
| 2026-02-27 | Fri | test (random) |  | DJF | calm | airplaneslive | 20 / 16 | 10 |
| 2026-03-31 | Tue | test (random) |  | MAM | wind | airplaneslive | 10 / 8 | 2 |
| 2026-04-25 | Sat | test (random) |  | MAM | calm | airplaneslive | 5 / 5 | 6 |
| 2026-04-28 | Tue | test (random) |  | MAM | storm | airplaneslive | 11 / 10 | 2 |
| 2026-08-19 | Wed | test (random) |  | JJA | wind | opensky | 12 / 9 | 4 |
| 2025-08-11 | Mon | train (random weekday) | 2 | JJA | calm | airplaneslive | 14 / 11 | 4 |
| 2025-08-25 | Mon | train (propeller-rich) | 3 | JJA | calm | airplaneslive | 30 / 22 | 24 |
| 2025-08-28 | Thu | train (bad weather) | 4 | JJA | storm | airplaneslive | 13 / 13 | 2 |
| 2025-09-01 | Mon | train (bad weather) | 3 | SON | storm | airplaneslive | 19 / 21 | 0 |
| 2025-09-03 | Wed | train (propeller-rich) | 3 | SON | wind | airplaneslive | 29 / 29 | 14 |
| 2025-09-17 | Wed | train (propeller-rich) | 0 | SON | calm | airplaneslive | 27 / 22 | 10 |
| 2025-09-18 | Thu | train (propeller-rich) | 2 | SON | calm | airplaneslive | 32 / 26 | 13 |
| 2025-09-20 | Sat | train (propeller-rich) | 0 | SON | wind | airplaneslive | 21 / 17 | 16 |
| 2025-09-21 | Sun | train (bad weather) | 4 | SON | storm | airplaneslive | 13 / 12 | 2 |
| 2025-10-23 | Thu | train (bad weather) | 3 | SON | storm | airplaneslive | 14 / 11 | 0 |
| 2025-12-02 | Tue | train (random weekday) | 3 | DJF | calm | airplaneslive | 21 / 21 | 4 |
| 2025-12-11 | Thu | train (random weekday) | 1 | DJF | calm | airplaneslive | 14 / 13 | 1 |
| 2026-01-09 | Fri | train (bad weather) | 1 | DJF | storm | airplaneslive | 7 / 8 | 0 |
| 2026-01-13 | Tue | train (propeller-rich) | 1 | DJF | wind | airplaneslive | 20 / 18 | 17 |
| 2026-02-01 | Sun | train (propeller-rich) | 3 | DJF | calm | airplaneslive | 24 / 22 | 8 |
| 2026-02-02 | Mon | train (propeller-rich) | 4 | DJF | wind | airplaneslive | 22 / 19 | 10 |
| 2026-02-03 | Tue | train (random weekday) | 0 | DJF | rain | airplaneslive | 8 / 8 | 4 |
| 2026-02-05 | Thu | train (propeller-rich) | 2 | DJF | rain | airplaneslive | 21 / 21 | 12 |
| 2026-02-11 | Wed | train (bad weather) | 4 | DJF | rain | airplaneslive | 22 / 21 | 4 |
| 2026-02-12 | Thu | train (bad weather) | 2 | DJF | rain | airplaneslive | 18 / 18 | 0 |
| 2026-02-16 | Mon | train (bad weather) | 0 | DJF | rain | airplaneslive | 10 / 10 | 0 |
| 2026-02-26 | Thu | train (propeller-rich) | 0 | DJF | calm | airplaneslive | 30 / 25 | 13 |
| 2026-03-14 | Sat | train (bad weather) | 2 | MAM | rain | airplaneslive | 5 / 5 | 2 |
| 2026-03-23 | Mon | train (random weekday) | 0 | MAM | calm | airplaneslive | 22 / 21 | 4 |
| 2026-03-25 | Wed | train (propeller-rich) | 4 | MAM | rain | airplaneslive | 26 / 24 | 4 |
| 2026-04-02 | Thu | train (random weekday) | 1 | MAM | wind | airplaneslive | 11 / 12 | 2 |
| 2026-04-03 | Fri | train (propeller-rich) | 3 | MAM | calm | airplaneslive | 19 / 15 | 12 |
| 2026-04-05 | Sun | train (bad weather) | 3 | MAM | storm | airplaneslive | 7 / 5 | 1 |
| 2026-04-07 | Tue | train (propeller-rich) | 4 | MAM | calm | airplaneslive | 17 / 15 | 13 |
| 2026-04-23 | Thu | train (propeller-rich) | 3 | MAM | calm | airplaneslive | 19 / 17 | 9 |
| 2026-05-03 | Sun | train (bad weather) | 0 | MAM | storm | airplaneslive | 13 / 13 | 2 |
| 2026-05-05 | Tue | train (bad weather) | 1 | MAM | storm | airplaneslive | 16 / 16 | 1 |
| 2026-05-18 | Mon | train (random weekday) | 2 | MAM | storm | airplaneslive | 15 / 17 | 2 |
| 2026-05-25 | Mon | train (propeller-rich) | 2 | MAM | calm | airplaneslive | 31 / 22 | 17 |
| 2026-06-10 | Wed | train (random weekday) | 1 | JJA | storm | mixed | 15 / 16 | 5 |
| 2026-06-13 | Sat | train (propeller-rich) | 2 | JJA | calm | mixed | 23 / 14 | 29 |
| 2026-06-25 | Thu | train (propeller-rich) | 4 | JJA | calm | mixed | 35 / 25 | 22 |
| 2026-06-28 | Sun | train (propeller-rich) | 1 | JJA | wind | mixed | 29 / 23 | 21 |
| 2026-07-16 | Thu | train (bad weather) | 0 | JJA | storm | mixed | 27 / 22 | 15 |
| 2026-07-22 | Wed | train (random weekday) | 0 | JJA | calm | mixed | 17 / 14 | 7 |
| 2026-07-27 | Mon | train (propeller-rich) | 4 | JJA | wind | mixed | 34 / 27 | 29 |
| 2026-08-20 | Thu | train (bad weather) | 4 | JJA | storm | opensky | 8 / 8 | 0 |
| 2026-08-28 | Fri | train (bad weather) | 3 | JJA | storm | opensky | 13 / 11 | 4 |
| 2026-09-09 | Wed | train (bad weather) | 2 | SON | storm | opensky | 17 / 18 | 6 |
| 2026-09-18 | Fri | train (propeller-rich) | 1 | SON | calm | opensky | 25 / 23 | 14 |
| 2026-09-25 | Fri | train (random weekday) | 1 | SON | calm | opensky | 24 / 21 | 2 |
| 2026-10-06 | Tue | train (random weekday) | 4 | SON | calm | opensky | 17 / 17 | 1 |
| 2026-10-15 | Thu | train (random weekday) | 2 | SON | calm | opensky | 9 / 9 | 2 |

### Build of the 60 days

Counts with every passage within 5 km, before the minimum elevation of 5° (R73). With it, the 1,741 training passages become 1,280 and the 159,563 positive
seconds 110,158.

| role | station | station_days | uptime_mean | uptime_min | positive | dont_care | negative | passages |
|---|---|---|---|---|---|---|---|---|
| test | ACRAS1-8 | 12 | 96.1 | 85.3 | 11419 | 40325 | 985056 | 147 |
| test | ACRAS2-8 | 12 | 100.0 | 100.0 | 13005 | 39200 | 984595 | 125 |
| train | ACRAS1-8 | 48 | 94.7 | 80.5 | 73526 | 219518 | 3854156 | 923 |
| train | ACRAS2-8 | 48 | 97.9 | 59.0 | 86037 | 208196 | 3852967 | 818 |

Station-days below 90% uptime:

| day | station | uptime % |
|---|---|---|
| 2025-08-25 | ACRAS1-8 | 89.2 |
| 2025-08-27 | ACRAS1-8 | 88.7 |
| 2025-08-28 | ACRAS1-8 | 88.2 |
| 2025-09-01 | ACRAS1-8 | 80.5 |
| 2025-09-03 | ACRAS1-8 | 88.5 |
| 2025-09-17 | ACRAS1-8 | 87.0 |
| 2025-09-21 | ACRAS1-8 | 83.1 |
| 2026-02-03 | ACRAS2-8 | 86.4 |
| 2026-02-05 | ACRAS2-8 | 59.0 |
| 2026-04-25 | ACRAS1-8 | 88.7 |
| 2026-04-28 | ACRAS1-8 | 85.3 |
| 2026-05-03 | ACRAS1-8 | 87.6 |
| 2026-05-05 | ACRAS1-8 | 83.8 |
| 2026-05-18 | ACRAS1-8 | 83.3 |
| 2026-05-18 | ACRAS2-8 | 63.2 |
| 2026-06-10 | ACRAS1-8 | 88.5 |
| 2026-10-06 | ACRAS1-8 | 87.3 |
| 2026-10-15 | ACRAS1-8 | 89.8 |

### Hours and days added later

| What | Number | Ruling |
|---|---|---|
| Hours with a propeller passage on the other days, 10 min before and one minute after | 6,046 station-hours, 7,901 passages (1,536 pistons) on 402 days; then 554 hours (786 passages) of days without sound in the noon probe | R74, R80 |
| Hours with a helicopter within 5 km | 1,626 passes on 309 days (889 Sauverny, 737 Tannay), 1,581 hours, of which 768 were new (19 GB) | R82 |
| Built from both | 7,368 hours downloaded, **6,844 kept** on 768 station-days (407 days); 471 hours without sound (447 at Tannay), 53 faulty Tannay hours | R83 |
| Left for training | 401 days once the held-out days of the first approach and their neighbours are out; 384 after the winter days moved to the folds | R82, R83, entry 18 |
| Winter validation days | 17 days from November to February, 34 station-days, 295 passages (39 pistons) | R84, R85 |
| Summer 2025, not kept | 655 hours of 46 days (2025-06-16 to 08-06), 852 usable passages (153 pistons), low frequencies (VLF) missing | R88, entry 19 |
| Ordinary hours, without any propeller, not kept | 1,500 hours downloaded (1,100 with a jet within 5 km), 1,395 kept; 35 GB of traffic | entry 42 |

| Data set | Size |
|---|---|
| Training passages outside the test days with sound | 9,688 of 10,173 (entry 20): 1,932 pistons and 7,756 turboprops |
| `packs`, the 5 Hz inputs | 32.1 million seconds, 10 GB; about 592,000 windows per training pass |
| `wide`, the 1 Hz inputs and direction maps | 43 GB |
| Training seconds per fold | about 58,000 with the 60 days alone, about 580,000 with the extra hours |
| Scored on the 61 validation days | 1,422 passages: 331 pistons and 1,091 turboprops |

**Little variety:** about 55% of the extra passages are PC-12s, so most of what the networks hear as "a propeller" is one type of turboprop on one kind of path.
Known flaws of these files: [`directions.md`](directions.md).

**Quality checks of the sound.** Left out by name: Tannay on 2026-04-02, 04-03, 04-05 and 04-07 (R72) and Sauverny from 2025-06-16 to 06-29. An extra hour is dropped when its
median level from 400 to 800 Hz is above -87 dB (faulty Tannay hours: -85 to -76 dB; on good days 1 hour of about 2,800 is above), or when the level from 40 to 500 Hz is under
-105 dB (dead microphone, about -119 dB; quietest winter night at Tannay: -103 dB) (R83, R88). Holes of 10 min or more in the flight data between 05:00 and 21:00 UTC
are don't-care: 64 days have one (R88).

### Far radius and ground rule: earlier vs current

Whole period, days with 24 flight hours.

| far radius and ground rule | station | days | positive % | don't-care % | negative % | don't-care only from unknown types % | passages |
|---|---|---|---|---|---|---|---|
| 8 km, ground counted | ACRAS1-8 | 487 | 1.39 | 3.29 | 95.33 | 0.06 | 7188 |
| 8 km, ground counted | ACRAS2-8 | 487 | 1.69 | 2.15 | 96.16 | 0.04 | 6387 |
| 10 km, ground counted | ACRAS1-8 | 487 | 1.39 | 11.48 | 87.14 | 1.87 | 7188 |
| 10 km, ground counted | ACRAS2-8 | 487 | 1.69 | 5.61 | 92.71 | 0.13 | 6387 |
| 10 km, ground ignored (current) | ACRAS1-8 | 487 | 1.39 | 4.36 | 94.26 | 0.04 | 7184 |
| 10 km, ground ignored (current) | ACRAS2-8 | 487 | 1.69 | 4.09 | 94.23 | 0.04 | 6383 |

### Aircraft classes (audit)

Aircraft heard within 10 km of a station over the whole period (one aircraft counted once per class, whatever the number of days):

| class | aircraft | station-days | of which within 5 km | airborne within far radius |
|---|---|---|---|---|
| helicopter | 203 | 2808 | 1214 | 2808 |
| jet | 7478 | 195030 | 166489 | 190619 |
| propeller | 1139 | 17861 | 11389 | 17627 |
| unknown | 147 | 3072 | 119 | 227 |

How the type was found (aircraft-station-days within the far radius):

| type_source | station_days | aircraft |
|---|---|---|
| adsb | 214697 | 8745 |
| none | 3070 | 146 |
| opensky_type | 1004 | 76 |

Aircraft-station-days classified only thanks to the OpenSky fallback for ADS-B codes unknown to Doc 8643 (the fix of R68): 0, of which 0 propeller (ADS-B codes: none).

Most frequent propeller types (passages within 5 km, whole period):

| type | description | engine | passages (both stations) | aircraft within 5 km | aircraft airborne within 10 km |
|---|---|---|---|---|---|
| PC12 | L1T | turboprop | 7515 | 157 | 214 |
| DH8D | L2T | turboprop | 1477 | 17 | 20 |
| P28B | L1P | piston | 668 | 7 | 7 |
| P28A | L1P | piston | 487 | 11 | 21 |
| AT72 | L2T | turboprop | 472 | 6 | 9 |
| AT76 | L2T | turboprop | 385 | 9 | 9 |
| BE20 | L2T | turboprop | 266 | 22 | 40 |
| TBM7 | L1T | turboprop | 200 | 13 | 31 |
| P32R | L1P | piston | 134 | 6 | 6 |
| B350 | L2T | turboprop | 132 | 11 | 11 |
| AT75 | L2T | turboprop | 116 | 5 | 6 |
| S22T | L1P | piston | 104 | 24 | 41 |
| P28R | L1P | piston | 99 | 10 | 13 |
| TBM9 | L1T | turboprop | 88 | 15 | 30 |
| DA40 | L1P | piston | 85 | 11 | 17 |
| SR22 | L1P | piston | 74 | 29 | 45 |
| PA46 | L1P | piston | 69 | 11 | 30 |
| P28S | L1P | piston | 64 | 3 | 6 |
| DR40 | L1P | piston | 55 | 20 | 38 |
| P180 | L2T | turboprop | 55 | 14 | 16 |

Propeller passages within 5 km, whole period:

| station | piston | turboprop | total | piston % |
|---|---|---|---|---|
| ACRAS1-8 | 1490 | 5694 | 7184 | 20.7 |
| ACRAS2-8 | 964 | 5419 | 6383 | 15.1 |

Aircraft of unknown type within 10 km: 147 aircraft, 3072 aircraft-station-days. Their ADS-B type codes (most frequent first): GND (2169), (none) (437), SERV (423), ULAC (27), ZZZZ (5), GLID (4), BALL (3), CLON (2), GLIM (1), A33E (1).
Gyrocopters and tiltrotors (description G... or T..., class unknown by rule) within 10 km: 1 aircraft (CLON).

### Audibility vs distance

Line excess (dB): how far the strongest narrow line of 40 to 500 Hz rises above the station's background (method in `src/acras_v2/research/audibility.py`). Training days only. Figure: [`audibility_vs_distance_v2.png`](figures/audibility_vs_distance_v2.png), tables in
[`artifacts/tables/v2/audibility/`](../artifacts/tables/v2/audibility/).

Reference seconds (background: no aircraft nearby, daytime; jet: a jet within 3 km, no propeller):

| station | seconds | n | p50 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|
| ACRAS1-8 | background | 117811 | 11.1 | 22.2 | 26.1 | 32.0 |
| ACRAS1-8 | jet | 11939 | 10.0 | 13.6 | 15.2 | 19.9 |
| ACRAS2-8 | background | 99853 | 12.4 | 22.5 | 25.6 | 30.2 |
| ACRAS2-8 | jet | 303044 | 11.0 | 17.8 | 20.9 | 27.2 |

Seconds around propeller passages, by airborne slant range: median line excess, and share of seconds above the station's background p95 (5% of background seconds are above it by construction).

**ACRAS1-8**

| km | turboprop median dB | turboprop % above p95 | turboprop n | piston median dB | piston % above p95 | piston n |
|---|---|---|---|---|---|---|
| 0-1 | 10.7 | 0.0 | 75 | 25.0 | 42.2 | 695 |
| 1-2 | 16.5 | 7.4 | 350 | 29.6 | 79.1 | 1491 |
| 2-3 | 20.6 | 16.1 | 2707 | 27.6 | 56.9 | 2282 |
| 3-4 | 21.0 | 22.7 | 3113 | 23.0 | 38.4 | 3052 |
| 4-5 | 14.8 | 15.9 | 31025 | 21.2 | 33.6 | 5665 |
| 5-6 | 13.0 | 10.5 | 19359 | 16.7 | 21.9 | 5055 |
| 6-7 | 12.5 | 9.3 | 13415 | 14.8 | 13.8 | 4580 |
| 7-8 | 12.3 | 7.7 | 9647 | 13.2 | 12.0 | 4181 |
| 8-9 | 12.2 | 7.3 | 9663 | 12.6 | 11.6 | 4130 |
| 9-10 | 11.9 | 6.8 | 9523 | 12.6 | 8.5 | 4074 |
| 10-11 | 11.5 | 6.2 | 9291 | 12.3 | 6.2 | 3265 |
| 11-12 | 11.4 | 5.1 | 7669 | 12.4 | 4.9 | 1843 |

**ACRAS2-8**

| km | turboprop median dB | turboprop % above p95 | turboprop n | piston median dB | piston % above p95 | piston n |
|---|---|---|---|---|---|---|
| 0-1 | 17.6 | 10.5 | 19 | 24.9 | 41.2 | 85 |
| 1-2 | 15.3 | 5.6 | 10667 | 23.0 | 35.2 | 651 |
| 2-3 | 16.8 | 14.2 | 16606 | 25.8 | 51.1 | 953 |
| 3-4 | 16.1 | 14.2 | 14201 | 21.7 | 31.8 | 2402 |
| 4-5 | 15.8 | 13.0 | 14597 | 19.1 | 23.0 | 3638 |
| 5-6 | 14.4 | 9.2 | 13995 | 16.6 | 15.7 | 3537 |
| 6-7 | 13.8 | 8.6 | 13019 | 15.1 | 11.9 | 3082 |
| 7-8 | 13.5 | 8.3 | 10777 | 14.6 | 8.6 | 2660 |
| 8-9 | 13.2 | 6.2 | 7708 | 14.4 | 8.7 | 2257 |
| 9-10 | 13.3 | 5.8 | 6220 | 14.4 | 9.5 | 2058 |
| 10-11 | 13.2 | 5.6 | 3863 | 13.5 | 5.9 | 1381 |
| 11-12 | 13.2 | 4.9 | 3221 | 13.1 | 4.2 | 1478 |

### Values of the raw blocks

Value percentiles per block (training days, valid frames, 1 in 60 seconds):

| station | block | p0.1 | p1 | median | p99 | p99.9 | zero % |
|---|---|---|---|---|---|---|---|
| ACRAS1-8 | lf_spectrogram | -178.0 | -161.0 | -100.0 | -45.0 | -29.0 | 0.0 |
| ACRAS1-8 | lf_azimuth | 0.0 | 0.0 | 2.0 | 10.0 | 20.0 | 12.6 |
| ACRAS1-8 | lf_elevation | 0.0 | 0.0 | 0.0 | 16.0 | 27.0 | 51.3 |
| ACRAS1-8 | vlf_spectrogram | -103.0 | -95.0 | -66.0 | -30.0 | -19.0 | 0.0 |
| ACRAS1-8 | vlf_azimuth | 0.0 | 0.0 | 5.0 | 29.0 | 37.0 | 11.6 |
| ACRAS1-8 | vlf_elevation | 0.0 | 0.0 | 11.0 | 37.0 | 42.0 | 5.3 |
| ACRAS2-8 | lf_spectrogram | -171.0 | -146.0 | -87.0 | -23.0 | -10.0 | 0.0 |
| ACRAS2-8 | lf_azimuth | 0.0 | 0.0 | 2.0 | 20.0 | 30.0 | 31.2 |
| ACRAS2-8 | lf_elevation | 0.0 | 0.0 | 5.0 | 29.0 | 37.0 | 27.3 |
| ACRAS2-8 | vlf_spectrogram | -110.0 | -99.0 | -57.0 | -21.0 | -11.0 | 0.0 |
| ACRAS2-8 | vlf_azimuth | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| ACRAS2-8 | vlf_elevation | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

Spread of per-bin mean and std:

| station | block | bin mean min | bin mean max | bin std min | bin std median | bin std max |
|---|---|---|---|---|---|---|
| ACRAS1-8 | lf_spectrogram | -169.2 | -55.6 | 4.8 | 6.7 | 22.6 |
| ACRAS1-8 | lf_azimuth | 1.2 | 5.2 | 1.7 | 2.0 | 3.7 |
| ACRAS1-8 | lf_elevation | 0.2 | 5.4 | 0.8 | 2.9 | 4.5 |
| ACRAS1-8 | vlf_spectrogram | -79.1 | -49.3 | 9.0 | 11.2 | 13.5 |
| ACRAS1-8 | vlf_azimuth | 3.5 | 14.6 | 4.2 | 4.6 | 10.7 |
| ACRAS1-8 | vlf_elevation | 4.4 | 16.7 | 4.0 | 9.0 | 10.3 |
| ACRAS2-8 | lf_spectrogram | -153.9 | -48.9 | 5.4 | 17.4 | 30.4 |
| ACRAS2-8 | lf_azimuth | 1.8 | 5.3 | 2.4 | 3.2 | 6.5 |
| ACRAS2-8 | lf_elevation | 0.6 | 11.8 | 2.3 | 6.0 | 7.5 |
| ACRAS2-8 | vlf_spectrogram | -90.5 | -47.6 | 11.5 | 15.2 | 16.6 |
| ACRAS2-8 | vlf_azimuth | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| ACRAS2-8 | vlf_elevation | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Windows kept by the all-frames-valid rule (share of valid frames whose window is complete):

| station | valid frames | N=10 kept % | N=30 kept % | N=60 kept % | N=120 kept % |
|---|---|---|---|---|---|
| ACRAS1-8 | 3928707 | 99.8 | 99.4 | 98.7 | 97.5 |
| ACRAS2-8 | 4060752 | 100.0 | 99.9 | 99.9 | 99.8 |

## 4. Preprocessing and inputs

"Measured" means chosen from a measurement on our data, "reasoned" chosen by argument.

| Setting | Value | Support | Ruling |
|---|---|---|---|
| Positive second | propeller within 5 km and at least 5° above the horizon, at the time the sound left the aircraft; also with a jet nearby | 5 km given by IAV, 5° measured | R61, R73 |
| Don't-care second | propeller between 5 and 10 km or under 5°, unknown type within 10 km, 60 s around the start or the end of a track, hole in the flight data | reasoned | R61, R65, R68, R88 |
| Objects on the ground | ignored | measured | R69 |
| Frequency range | 40 to 800 Hz | measured | R75 |
| Background | minus the median of the past 10 min, per 1 Hz bin, updated every minute | measured: 5 to 60 min are equivalent, 1 min is worse | R75 |
| After a gap | at least 5 valid minutes in the past 10 | measured: costs 0.2% of the positive seconds | R75 |
| Scale | divided by 10 dB, the same for every band and station | reasoned | R75 |
| Frequency detail | first networks: 152 bands of 5 Hz; fixed reference: 1 Hz bins; **final model: 152 bands that grow by 2% from 40 to 800 Hz** | entries 29 and 38 | R75, R91 |
| Direction | elevation, azimuth speed, peak strength; **window CNN of the final model: full maps of azimuth and elevation**, turned around the main direction. Never the raw azimuth | measured: the azimuth alone separates propellers at Sauverny (area under the ROC curve 0.71) | R75, R91 |
| Very low frequencies (0 to 40 Hz) | left out | measured, then entries 22, 29 and 30 | R75 |
| Window | window CNN: the last 30 s; sequence network: 135 s of past | entries 7, 24, 25 | R76, R89 |
| Positive seconds in training | a new random fifth at each pass | reasoned | R76 |
| Negatives | 3 per positive: 25% loud, 25% with a jet or a helicopter nearby, 50% random | reasoned | R70, R76 |
| Weight of a positive second | 1 at the closest approach, less by a factor e per km further away, never under 0.1 | entry 37 | R91 |
| Harder examples | half of the sequences weakened by up to 10 dB and mixed with another one, frequencies moved by up to 5%, one part hidden, level changed by up to 3 dB | entries 34 and 46 | R91 |
| Days next to a test or validation day | left out of the training | reasoned | R75, R80 |
| Faint passages | stay positive in training | entry 20 | R76 |

The same steps in the first approach: §10.6 of
[`experiment_record.md`](experiment_record.md#106-same-step-two-versions).

## 5. The 37 hand-made features

The simple models (logistic regression, LightGBM) read 37 numbers per second. They are listed here exactly, with the
reason for each choice. Code: `src/acras_v2/models/features.py`. Each setting is
marked as *measured* (chosen from a measurement on our data), or *reasoned* (chosen by argument, not tuned).

### Principles

- **Past only.** Every feature of second t is computed from the window of the last 30 s, ending at t. A live detector
  can compute it. Where a second of the window is missing, or its background is unknown, the features are NaN and the
  detector gives no output.
- **Relative to the background.** Levels are in dB above the background: per 1 Hz bin, the median of the past 10 minutes,
  updated every minute (*measured*: 5 to 60 min are equivalent, 1 min is worse). After subtraction, 0 dB means as loud as
  usual for this bin at this station. No absolute level is used: its reference is unknown and differs between stations.
- **1 Hz bins for lines, 5 s means in time.** A propeller line is 1 to 2 Hz wide; a 5 Hz band would dilute it and blur
  its frequency (*reasoned*). One second alone is too noisy (about 5.6 dB per bin, *measured*), so lines are read on
  means of 5 s.
- **Window of 30 s**, split into 6 blocks of 5 s for the line and direction features, and into 10 s parts for levels
  (*reasoned*; entry 7 tried 10 and 60 s).
- **Frequency range 40 to 800 Hz.** Below 40 Hz the LF data are cut by the sensor's high-pass filter. 800 Hz is the top of
  the LF data. The VLF band (0 to 40 Hz) is left out (*measured*: no information at Sauverny; at Tannay a loud VLF points
  away from a propeller).
- **No raw azimuth.** Only changes of direction enter. *Measured:* the azimuth alone, learned on other days and with no
  sound at all, already separates propellers at Sauverny (area under the ROC curve 0.71): a model would learn the flight
  paths of the site, not the sound of a propeller.

A *line* is a narrow peak in the spectrum. Its *strength* is how far one 1 Hz bin stands above the median of the bins
within ±10 Hz. Broadband sound (jets, wind, traffic) raises the bin and its neighbours together, so it makes no line.
A *block* is one of the 6 means of 5 s in the window.

### Loudness (16)

| Feature | One number per second | Why |
|---|---|---|
| `level_<band>` ×7 | Mean level of the band over the last 10 s | A passage raises the level; the band says where the energy is |
| `change_<band>` ×7 | That level minus the same level over the first 10 s of the window | A passage rises over tens of seconds; a steady machine or wind does not |
| `level_spread` | Standard deviation of the 80 to 500 Hz level over the 30 s | Gusts and bangs are irregular; a passage changes smoothly |
| `spectrum_centre_hz` | Power-weighted mean frequency of the excess energy, last block | Which part of the spectrum is louder than usual |

Bands, in Hz: 40–80, 80–120, 120–200, 200–300, 300–500, 500–650, 650–800. The edges are *reasoned* and not tuned: 80 to
200 Hz holds the blade passing frequency of most propellers, 200 to 500 Hz its first multiples, 40 to 80 Hz wind and
distant jets. The 650 to 800 Hz band is kept apart because it is *measured* to separate turboprops from the background at
Sauverny better than 500 to 650 Hz (area under the ROC curve 0.62 to 0.71 against 0.54 to 0.60).

### Lines (11)

A propeller makes lines at its blade passing frequency (shaft speed × number of blades, about 70 to 160 Hz) and at its
multiples. As the aircraft passes, the Doppler effect lowers them: the heard frequency is f / (1 − v/c) on approach and
f / (1 + v/c) on departure. At 60 m/s a 100 Hz line goes from about 121 Hz to 85 Hz over a pass straight above the
station.

| Feature | One number per second | Why |
|---|---|---|
| `line_db`, `line_hz` | Strongest line in 60 to 400 Hz in the last block: strength and frequency | The main propeller signature |
| `line_2nd_db` | Strongest other line, more than 5 Hz away from the first | A propeller makes several lines; a single hum makes one |
| `line_low_db`, `line_high_db` | Strongest line in 60 to 160 Hz, and in 160 to 500 Hz | Blade rate apart from its multiples and engine lines |
| `n_lines` | Number of local peaks above 8 dB in 60 to 400 Hz, last block | Rich line content |
| `line_db_mean`, `line_db_max` | Mean and maximum of the strongest line over the 6 blocks | A passage lasts; a line in one block only can be a click |
| `line_moves_hz` | Median jump of its frequency from block to block | A machine line stays put; noise jumps at random |
| `line_slope_hz_s` | Median step of its frequency between blocks, in Hz/s | The Doppler slide of a passing aircraft |
| `line_seen_share` | Share of the 6 blocks whose strongest line is above 8 dB | Persistence of the line |

The search range (60 to 400 Hz), the neighbourhood (±10 Hz) and the 8 dB threshold are *reasoned*, not tuned.

### Harmonics (3)

| Feature | One number per second | Why |
|---|---|---|
| `harmonic_db`, `harmonic_hz` | Best family f, 2f, 3f, 4f with f in 60 to 160 Hz, last block: its strength and f | Lines at exact multiples are the signature of a rotating propeller |
| `harmonic_db_mean` | That strength averaged over the 6 blocks | Persistence of the family |

Details (*reasoned*): the k-th line is looked for within ±k Hz of k·f, because an error of 1 Hz on f becomes k Hz on k·f.
Each line is capped at 15 dB before the mean, so that one strong line cannot make a family on its own.

### Direction (7)

They are read from the DOA correlograms: per second, how strongly coherent sound arrives from each azimuth (180 bins of 2°)
and elevation (45 bins of 2°). The correlograms are first averaged over 3 s.

| Feature | One number per second | Why |
|---|---|---|
| `elevation_deg` | Median, over the 6 blocks, of the elevation of the strongest direction | Aircraft are above; roads, trains and works are near 0° |
| `elevation_spread_deg`, `elevation_change_deg` | How much that elevation varies, and its change from the first two blocks to the last two | A passing aircraft climbs in the sky and sets again |
| `azimuth_speed_deg_s` | Median turn of the strongest azimuth between blocks, in °/s | An aircraft crosses the sky; a fixed source keeps its azimuth |
| `azimuth_jumps_deg` | Median deviation of those turns from their median | Irregular turns mean no single source (wind, diffuse noise) |
| `direction_peak`, `direction_contrast` | Height of the azimuth peak, and peak minus median, last 10 s | One dominant source against diffuse sound |

Only turns enter, never the azimuth itself. When several azimuth bins tie for the peak, their circular mean is taken, so
the result does not depend on where north is.

### What LightGBM used, and what was measured

- **Share of the total gain** (run `lightgbm`): mean line strength 32%, slope of the line frequency 10%, maximum line
  strength 6%, line frequency 5%; `line_seen_share` close to 0. The share only says what the trees use: correlated
  features split it between them, so a low share does not mean a feature carries no information.
- **Direction removed** (entry 1c): score 0.634 against 0.641, difference -0.008 (95% interval -0.031 to +0.008),
  better on 2 of 5 folds, so no clear effect overall. The stations disagree: recall at 5 false alarms per station-day
  goes from 68% to 59% at Sauverny and from 64% to 68% at Tannay. Kept: with the extra hours, LightGBM loses 0.030
  without direction, at Sauverny only (entry 6).
- **One feature alone** (`line`, the strongest line): score 0.038. Jets, trains and machines also make lines, so the
  combination matters: logistic regression reaches 0.246 and LightGBM 0.641.

### Limits and next steps

- The features, band edges and thresholds were chosen by hand and are not tuned.
- Planned and not done: rank the 37 features one by one (no training), then remove one group at a time.
- Only the strongest line is followed from block to block. A line tracked over the 30 s (its own frequency path) could
  help with pistons, whose lines are weaker. Idea, not planned.
- Raw azimuth per station, as a detector adapted to one site and reported as such. Idea, not done ([`directions.md`](directions.md)).
- The CNN of entry 2 reads the spectrogram itself (5 Hz bands) and learns its own summaries. With the same data it
  scores 0.740 against 0.645: the difference is what the hand-made features miss.
