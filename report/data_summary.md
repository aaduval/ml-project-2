# ACRAS dataset summary

Data run of 2026-12-01 on one laptop, following `docs/runbook.md` §1 to §5 with 26 study weeks
(13 summer, 13 winter; ruling R35) on branch `aaduval/feat/more-study-weeks`. Aggregate numbers
only; no data files are committed. The rulings cited are in
`docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md` on that branch.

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

ACRAS1-8 moved from its configured prior of -2.0 s.

## Labels (seconds, after the second `label` pass)

| Station | 0 none | 1 propeller | 2 jet/heli | 3 unsure |
|---|---|---|---|---|
| ACRAS1-8 | 6,853,541 (47.2 %) | 3,396 | 31,682 (0.2 %) | 7,626,581 (52.5 %) |
| ACRAS2-8 | 6,003,087 (46.9 %) | 16,674 | 1,161,418 (9.1 %) | 5,606,021 (43.8 %) |

## Noise maps

Four maps (2 stations x summer/winter), from 743,158 to 1,191,409 background seconds each.

## Training windows (`data/processed/windows`)

| Station | 0 none | 1 propeller | 2 jet/heli | Total |
|---|---|---|---|---|
| ACRAS1-8 | 3,175 | 635 | 1,259 | 5,069 |
| ACRAS2-8 | 16,485 | 3,297 | 6,594 | 26,376 |
| Both | 19,660 | 3,932 | 7,853 | 31,445 |

3,932 propeller windows meet the 3,000 target. None is 5.0 x propeller at both stations; jet/heli is
1.98 x and 2.0 x propeller. 48 week files (the four station-weeks with every day faulty have none)
take 466 MB. No window has a non-finite feature, a duplicate timestamp, or a time on an eval or
robustness day.

Propeller windows per cross-validation group (`n_groups` = 13; group i pairs the i-th summer and
the i-th winter study week):

| Group | Weeks | ACRAS1-8 | ACRAS2-8 | Both |
|---|---|---|---|---|
| 0 | 2025-06-16, 2025-10-13 | 29 | 568 | 597 |
| 1 | 2025-06-23, 2025-11-10 | 19 | 160 | 179 |
| 2 | 2025-07-07, 2025-11-24 | 51 | 437 | 488 |
| 3 | 2025-07-21, 2025-12-08 | 13 | 251 | 264 |
| 4 | 2025-07-28, 2025-12-22 | 17 | 426 | 443 |
| 5 | 2025-08-04, 2025-12-29 | 47 | 213 | 260 |
| 6 | 2025-08-11, 2026-01-05 | 38 | 406 | 444 |
| 7 | 2025-08-18, 2026-01-12 | 77 | 205 | 282 |
| 8 | 2025-08-25, 2026-01-19 | 37 | 51 | 88 |
| 9 | 2026-07-13, 2026-01-26 | 45 | 67 | 112 |
| 10 | 2026-07-20, 2026-02-02 | 111 | 209 | 320 |
| 11 | 2026-08-03, 2026-02-09 | 86 | 95 | 181 |
| 12 | 2026-08-10, 2026-03-16 | 65 | 209 | 274 |

## Deviations from the runbook's expected values

1. **Unsure share higher at ACRAS1-8 (52.5 %) than at ACRAS2-8 (43.8 %)**, the reverse of the
   expectation. Both stations have an aircraft inside its class's outer radius about half the
   time. At ACRAS2-8 jets pass within 3 km and become jet/heli; at ACRAS1-8 they stay 3 to 10 km
   away and become unsure. This is station geometry, not a labelling fault.
2. **Uneven cross-validation groups**: 88 to 597 propeller windows per group. Groups 8 and 9 are
   thin because ACRAS2-8 lost fault days in their summer weeks; ACRAS1-8 contributes 13 to 111 per
   group, so per-station fold metrics will have wide intervals.
3. **Window files 466 MB instead of about 1 to 2 GB.**
4. **ACRAS2-8 2026-07-13 sound came back empty**, the day after the listed outage 2026-07-08 to
   2026-07-12, which suggests the outage ran through 2026-07-13 (`outage_days` in
   `src/acras/config.py`).
