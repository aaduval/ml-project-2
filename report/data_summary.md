# ACRAS dataset summary

Data run of 2026-12-01 on one laptop, following `docs/runbook.md` §1 to §5 with 26 study weeks
(13 summer, 13 winter; ruling R35) on branch `aaduval/feat/more-study-weeks`. Aggregate numbers
only; no data files are committed. The rulings cited are in
`docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md` on that branch.

**Updated 2026-12-03 for ruling R43 (5 km training radius).** Calibration, labels, noise maps and
training windows were regenerated on 2026-12-02/03 with core radii of 5 km for PROP and JET and 3 km
for HELI (PROP outer radius 7 km), following the runbook §5 order R43 adds (calibrate, label,
noise-maps, calibrate, label, build-dataset). Download, passes and quality-gate sections are
unchanged: R43 needed no new sound.

## Download (runbook §3, §4)

| Item | Value |
|---|---|
| Flights on disk | 271 MB |
| Meteo on disk | 2.2 MB |
| Sound on disk | 12 GB |
| Planned sound slots (all downloaded) | 7,756: prop 1,522.5 h, other 521.5 h, none 716.5 h |
| Whole-day files (eval, robustness, val) | 64 (32 days x 2 stations) |
| `ERROR` lines in `logs/download.log` | 0 |

The HTTP 429 rate limits all cleared on retry. 188 sound requests came back empty. Most are
ACRAS1-8 from 2025-07-09 to 07-11 and from 2025-07-21 to 07-28, when that station recorded little
or nothing (2025-07-26 is entirely empty). The rest are ACRAS2-8 on 2025-07-21, 2025-11-24,
2026-02-03, 02-05, 02-06 and 2026-07-13.

Flight data from the API starts at 2025-06-15 20:00 UTC (a fixed start; the boundary did not move
between probes two hours apart), so no study week lies before it.

## Passes (182 study days)

| Station | All passes | Airborne PROP | PROP within 3 km | per study day | JET/HELI within 3 km |
|---|---|---|---|---|---|
| ACRAS1-8 | 167,049 | 6,311 | 524 | 2.9 | 3,428 |
| ACRAS2-8 | 169,411 | 6,411 | 1,711 | 9.4 | 40,676 |

Close PROP passes over both stations: 12.3 per study day (runbook expectation: 8 to 10).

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

**Val days.** One per study week (26). None could be replaced: a slot pre-screen of every day in
the failing weeks found no day that could pass at both stations. `acras quality` exits 1 listing
exactly these 14 val station-days:

| Station | Days | Reason |
|---|---|---|
| ACRAS1-8 | 2025-06-18, 2025-06-25 | fault (narrowband tones, see below) |
| ACRAS1-8 | 2025-07-23, 2025-07-30, 2025-08-09, 2025-08-13, 2025-08-23, 2025-08-27, 2026-07-18, 2026-07-22 | coverage 33 to 97 % |
| ACRAS2-8 | 2025-06-25, 2026-07-22, 2026-08-05, 2026-08-12 | fault |

**Study station-days dropped by `select_days`** (fault): 14 at ACRAS1-8 (all of 2025-06-16 to
06-29) and 34 at ACRAS2-8 (5 in 2025-06, 3 in 2025-08, 3 in 2025-12, 1 in 2026-03, 8 in 2026-07,
and all 14 days of the 2026-08 weeks). Labelled station-days: 168 at ACRAS1-8, 148 at ACRAS2-8.

**Fault findings.**
- ACRAS1-8 in June 2025 carries narrowband tones at 405 to 460 Hz near −60 dB, day and night, with
  the 400–800 Hz floor raised to about −94 dB (−108 dB on a clean day). This is not the Tannay
  50 Hz comb, but the fault flag is right to drop these days.
- ACRAS2-8 is flagged on every day of 2026-08-03 to 08-16, so the Tannay fault lasts into August
  2026. The two August 2026 weeks contribute ACRAS1-8 windows only.
- ACRAS2-8 flags on 2025-12-24, 2025-12-31 and 2026-03-18 are borderline (energy at the 400 Hz band
  edge, night floor near the −95 dB threshold): possibly early Tannay onset or weather.

## Calibration (`data/interim/calibration.json`)

| Station | `delta_s` | `n_passes` | `fallback` |
|---|---|---|---|
| ACRAS1-8 | -1.0 s | 2,650 | false |
| ACRAS2-8 | -1.0 s | 21,449 | false |

ACRAS1-8 moved from its configured prior of -2.0 s. Under R43 the delay fit still uses passes
within 3 km (`calib_km`) and gave exactly the same values. The audibility check now covers every
PROP pass reaching the 5 km core, on a fixed 90 s window around closest approach with noise-map
background seconds ignored: 1,533 passes are flagged inaudible (ACRAS1-8 1,272, ACRAS2-8 261),
against 246 under the old 3 km check.

## Labels (seconds, after the second `label` pass)

| Station | 0 none | 1 propeller | 2 jet/heli | 3 unsure |
|---|---|---|---|---|
| ACRAS1-8 | 6,776,364 (46.7 %) | 12,232 (0.1 %) | 1,806,604 (12.4 %) | 5,920,000 (40.8 %) |
| ACRAS2-8 | 5,956,692 (46.6 %) | 35,957 (0.3 %) | 2,911,681 (22.8 %) | 3,882,870 (30.4 %) |

Under the 3 km core (before R43) the propeller seconds were 3,396 and 16,674 and the jet/heli
seconds 31,682 and 1,161,418: the 5 km core turns most of the former 3 to 5 km "unsure" seconds
into propeller or jet/heli seconds.

## Noise maps

Four maps (2 stations x summer/winter), from 718,610 to 1,154,580 background seconds each.

## Training windows (`data/processed/windows`)

| Station | 0 none | 1 propeller | 2 jet/heli | Total |
|---|---|---|---|---|
| ACRAS1-8 | 11,155 | 2,231 | 4,462 | 17,848 |
| ACRAS2-8 | 35,550 | 7,110 | 14,220 | 56,880 |
| Both | 46,705 | 9,341 | 18,682 | 74,728 |

9,341 propeller windows (3,932 under the 3 km core) meet the 3,000 target. None is 5.0 x propeller
and jet/heli 2.0 x propeller at both stations. 48 week files (the four station-weeks with every day
faulty have none) take 1.1 GB. No window has a non-finite feature, a duplicate timestamp, or a time on an eval or
robustness day.

Propeller windows per cross-validation group (`n_groups` = 5, spec 6.7; within each season the
study weeks go round-robin by date to the groups, ruling R38):

| Group | Weeks | ACRAS1-8 | ACRAS2-8 | Both |
|---|---|---|---|---|
| 0 | 2025-06-16, 2025-08-04, 2025-10-13, 2025-12-29, 2026-02-02, 2026-07-20 | 674 | 2,184 | 2,858 |
| 1 | 2025-06-23, 2025-08-11, 2025-11-10, 2026-01-05, 2026-02-09, 2026-08-03 | 375 | 1,403 | 1,778 |
| 2 | 2025-07-07, 2025-08-18, 2025-11-24, 2026-01-12, 2026-03-16, 2026-08-10 | 690 | 1,882 | 2,572 |
| 3 | 2025-07-21, 2025-08-25, 2025-12-08, 2026-01-19 | 203 | 593 | 796 |
| 4 | 2025-07-28, 2025-12-22, 2026-01-26, 2026-07-13 | 289 | 1,048 | 1,337 |

## Deviations from the runbook's expected values

1. **Unsure share higher at ACRAS1-8 (40.8 %) than at ACRAS2-8 (30.4 %)**, the reverse of the
   expectation (52.5 % and 43.8 % under the 3 km core). Both stations have an aircraft inside its
   class's outer radius about half the time. At ACRAS1-8 jets more often stay 5 to 10 km away and
   become unsure. This is station geometry, not a labelling fault.
2. **Uneven cross-validation groups**: 796 to 2,858 propeller windows per group. Group 3 is the
   thinnest because ACRAS2-8 lost fault days in 2025-08-25 and ACRAS1-8 was largely silent in
   late July 2025; ACRAS1-8 contributes 203 to 690 per group, so per-station fold metrics will have
   wide intervals. Each threshold (validation) group still holds 6 to 10 usable val station-days.
3. **Window files 1.1 GB** (466 MB under the 3 km core), inside the expected 1 to 2 GB.
4. **ACRAS2-8 2026-07-13 sound came back empty**, the day after the listed outage 2026-07-08 to
   2026-07-12, which suggests the outage ran through 2026-07-13 (`outage_days` in
   `src/acras/config.py`).
