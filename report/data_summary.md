# ACRAS dataset summary

Data run of 2026-12-01 on one laptop, following `docs/runbook.md` §1 to §5 with 26 study weeks
(13 summer, 13 winter; ruling R35) on branch `aaduval/feat/more-study-weeks`. Aggregate numbers
only; no data files are committed. The rulings cited are in
`docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md`.

**Updated 2026-12-03 for ruling R43 (5 km training radius).** Calibration, labels, noise maps and
training windows were regenerated on 2026-12-02/03 with core radii of 5 km for PROP and JET and 3 km
for HELI (PROP outer radius 7 km), following the runbook §5 order R43 adds (calibrate, label,
noise-maps, calibrate, label, build-dataset). R43 needed no new sound.

**Updated 2026-12-10 for ruling R54 (29 study weeks).** Three weeks were added so that every month
has one: 2026-04-13 and 2026-09-14 (winter: season is summer only in May to August) and 2026-05-25
(summer), with val days 2026-04-15, 2026-05-30 and 2026-09-16. Flights, meteo, sound and passes were
downloaded and built on the laptop on 2026-12-08; calibration, labels, noise maps and training
windows were rebuilt on the SCITAS Kuma cluster (R50) the same day, in the R43 order. The tables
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
2026-12-01 counts by at most 27 passes.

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
