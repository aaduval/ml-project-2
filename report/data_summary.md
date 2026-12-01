# ACRAS dataset summary

Data run of 2026-12-01 on one laptop, following `docs/runbook.md` §1 to §5 with the code on
`aaduval/ml-pipeline` at `d675869`. Aggregate numbers only; no data files are committed.

## Download (runbook §3, §4)

| Item | Value |
|---|---|
| Flights on disk | 76 MB |
| Meteo on disk | 0.9 MB |
| Sound on disk | 5.3 GB |
| Planned sound slots (all downloaded) | 2,982: prop 632.5 h, none 271.2 h, other 178.4 h |
| Whole-day files (eval, robustness, val) | 32 (16 days x 2 stations) |
| `ERROR` lines in `logs/download.log` | 0 |

The HTTP 429 rate limits all cleared on their first retry. 30 sound requests at ACRAS2-8 came back
empty: 2 on 2026-02-03, 11 on 2026-02-05, 12 on 2026-02-06 and 5 on 2026-07-13. None of them is an
eval or val day.

## Passes (70 study days)

| Station | All passes | Airborne PROP | PROP within 3 km | per study day | JET/HELI within 3 km |
|---|---|---|---|---|---|
| ACRAS1-8 | 66,076 | 2,441 | 238 | 3.4 | 1,441 |
| ACRAS2-8 | 66,628 | 2,482 | 681 | 9.7 | 16,051 |

Close PROP passes over both stations: 13.1 per study day (runbook expectation: 8 to 10).

## Quality gate (runbook §4, plan Task 19 step 3)

**Gate rule.** Ruling R33 replaces "24 complete hours" with "at least 99 % of the day's seconds
present" (`Config.min_day_coverage`); the fault rule is unchanged. ACRAS1-8 never reached 24
complete hours on any of the 29 whole days scanned between 2025-06 and 2026-08. Every day has
2 to 5 dropouts of 2 to 6 minutes (99.4 to 99.9 % of seconds present), and several days at both
stations lose 5 s at local midnight, which spoils two hours.

**Eval days** (ruling R34):

| Day | Outcome |
|---|---|
| 2025-12-16, 2026-02-21 | kept (pass at both stations under R33) |
| 2026-07-29, 2026-08-01 | moved to `robustness_days` (ACRAS2-8 Tannay fault) |
| 2025-07-02, 2025-07-19 | new summer eval days: ACRAS1-8 99.4 % and 99.9 %, ACRAS2-8 100 %, no fault |

Summer 2026 cannot supply an eval day while ACRAS2-8 carries the fault, so the summer
replacements come from 2025.

**Val days replaced:** none. No day in the failing weeks reaches 99 % at ACRAS1-8.

**Val station-days skipped** (still failing, unreplaceable; `acras quality` exits 1 listing exactly these):

| Station | Day | Coverage | Fault |
|---|---|---|---|
| ACRAS1-8 | 2025-08-13 | 93.9 % | no |
| ACRAS1-8 | 2025-08-23 | 83.0 % | no |
| ACRAS1-8 | 2025-08-27 | 88.7 % | no |
| ACRAS1-8 | 2026-07-18 | 96.6 % | no |
| ACRAS1-8 | 2026-07-22 | 95.1 % | no |
| ACRAS2-8 | 2026-07-22 | 100.0 % | yes |

**Study station-days dropped by `select_days`** (fault): 11 at ACRAS2-8 (2025-08-26, 2025-08-30,
2025-08-31, 2026-07-14, 2026-07-15, 2026-07-19, 2026-07-21, 2026-07-22, 2026-07-23, 2026-07-25,
2026-07-26). Labelled station-days: 70 at ACRAS1-8, 59 at ACRAS2-8.

## Calibration (`data/interim/calibration.json`)

| Station | `delta_s` | `n_passes` | `fallback` |
|---|---|---|---|
| ACRAS1-8 | -1.0 s | 1,266 | false |
| ACRAS2-8 | -1.0 s | 8,618 | false |

ACRAS1-8 moved from its configured prior of -2.0 s.

## Labels (seconds, after the second `label` pass)

| Station | 0 none | 1 propeller | 2 jet/heli | 3 unsure |
|---|---|---|---|---|
| ACRAS1-8 | 2,792,880 (46.2 %) | 1,490 | 14,070 (0.2 %) | 3,239,560 (53.6 %) |
| ACRAS2-8 | 2,322,947 (45.6 %) | 4,504 | 509,505 (10.0 %) | 2,260,644 (44.3 %) |

The sweep veto of the second pass raised the unsure share by 0.4 points at ACRAS1-8 and by
1.5 points at ACRAS2-8. Shares do not differ between summer and winter.

## Noise maps

Four maps (2 stations x summer/winter), from 339,827 to 456,156 background seconds each.

## Training windows (`data/processed/windows`)

| Station | 0 none | 1 propeller | 2 jet/heli | Total |
|---|---|---|---|---|
| ACRAS1-8 | 1,485 | 297 | 583 | 2,365 |
| ACRAS2-8 | 4,385 | 877 | 1,754 | 7,016 |
| Both | 5,870 | 1,174 | 2,337 | 9,381 |

None is 5.0 x propeller at both stations; jet/heli is 1.96 x and 2.0 x propeller. Window files take
139 MB. No window has a non-finite feature, a duplicate timestamp, or a time on an eval or
robustness day.

Propeller windows per cross-validation group (a summer and a winter week each):

| Group | Weeks | ACRAS1-8 | ACRAS2-8 | Both |
|---|---|---|---|---|
| 0 | 2025-08-11, 2026-01-12 | 31 | 292 | 323 |
| 1 | 2025-08-18, 2026-01-19 | 68 | 192 | 260 |
| 2 | 2025-08-25, 2026-01-26 | 46 | 74 | 120 |
| 3 | 2026-07-13, 2026-02-02 | 61 | 109 | 170 |
| 4 | 2026-07-20, 2026-02-09 | 91 | 210 | 301 |

## Deviations from the runbook's expected values

1. **1,174 propeller windows, below the 3,000 target.** Windows track labels closely (one window per
   5 propeller seconds in 19 of 20 station-weeks), so the label rule sets the size. A second is
   PROP only when the propeller aircraft is within 3 km and is the only aircraft inside its
   class's outer radius (`_base_labels` in `src/acras/labels.py`; 10 km for jets). With Geneva
   jet traffic this keeps about 6.5 labelled seconds per close PROP pass. At the current yield of
   about 117 propeller windows per study week, 3,000 needs about 16 more weeks. `week_groups`
   requires as many summer weeks as winter weeks and as `n_groups`, so adding weeks also means
   changing `n_groups`. The alternative is to relax the isolation rule. The team decides which.
2. **Unsure share higher at ACRAS1-8 (53.6 %) than at ACRAS2-8 (44.3 %)**, the reverse of the
   expectation. Both stations have an aircraft inside the outer radius about 54 % of the time.
   At ACRAS2-8 jets pass within 3 km and become jet/heli. At ACRAS1-8 they stay 3 to 10 km away
   and become unsure. This is station geometry, not a labelling fault.
3. **Window files 139 MB instead of about 1 to 2 GB**, a consequence of item 1.
4. **ACRAS2-8 2026-07-13 sound came back empty.** That is the day after the listed outage
   2026-07-08 to 2026-07-12. It cost about 11 propeller windows and suggests the outage ran
   through 2026-07-13 (`outage_days` in `src/acras/config.py`).
