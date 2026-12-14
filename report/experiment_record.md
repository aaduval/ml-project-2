# ACRAS propeller detector: experiment record (26 Nov to 9 Dec 2026)

Fact sheet compiled 2026-12-09 for the report writers. Aggregate numbers only, each with its
source; no data file, score cache or sealed table was opened. Dataset numbers already in
`report/data_summary.md` are cited, not copied in full. Newest ruling wins where rulings differ.

**Source keys**

| Key | File |
|---|---|
| [Rn] | `docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md`, ruling n |
| [L date] | ledger `.superpowers/sdd/2026-11-26-acras-prop-detector/progress.md`, entry of that date (date as the ledger writes it) |
| [DS] | `report/data_summary.md` |
| [spec §] | `docs/superpowers/specs/2026-11-25-acras-prop-detector-design.md` |
| [crnn-spec §] | `docs/superpowers/specs/2026-12-07-crnn-sequence-model-design.md` |
| [hn-spec §] | `docs/superpowers/specs/2026-12-08-hard-negatives-motion-design.md` |
| [plan Tn] | `docs/superpowers/plans/2026-11-26-acras-prop-detector.md`, Task n |
| [crnn-plan], [hn-plan] | `docs/superpowers/plans/2026-12-08-crnn-and-readable-scores.md`, `…/2026-12-08-hard-negatives-motion.md` |
| [rp §] | `docs/research/2026-12-02-three-type-plan.md` |
| [rb §] | `docs/runbook.md` |
| [config] | `src/acras/config.py` at 40503be |
| [res/…] | `results/…` in the main clone (laptop) |
| [kuma/…] | job files fetched from Kuma: `~/.claude/jobs/af28ac61/tmp/r54/…` |
| [git h] | commit h (`git log development`) |

---

## 1. Timeline

| Date | What was done | Sources |
|---|---|---|
| 25 Nov (Wed) | Data audit (flights of 2026-07-18 and 2026-11-24, 9 aligned passes, ~470 days of coverage probes); design spec dated 2026-11-25; deadline 2026-12-17 (4-page report + code) | [spec header] |
| 26 Nov (Thu) | Spec and plan committed (d11c047 16:06, 4311ac3 16:24). Tasks 1-13 implemented the same day: config, sonic parsing, API client, aircraft types, geometry, flights/passes, meteo, sound slots, quality gate, labels, delay calibration/audibility, background (hum removal, noise maps, sweep), dataset/folds. Plan amended after an mle-workflow audit (b5902af: R6 val days, R7 quality report). Rulings R1-R32 made during Tasks 1-13. Runbook (7d6325b). | [git], [R1-R32] |
| 27 Nov (Fri) | OTHER label blocked near other-class aircraft (4b94382); negative quotas decoupled from jet windows (9a5be28, R32); calibrate progress log; missing-noise-map warning; runbook per-station checks; IAV kickoff guidance added to spec (dc70ef4) | [git] |
| 28-30 Nov | No commit, no ledger entry. Plan schedule had the overnight downloads on 29-30 Nov. | [plan schedule] |
| 1 Dec (Tue) | Data run on one laptop (runbook §1-5). Quality gate outcome: R33 (coverage rule), R34 (eval/robustness days). First 10 study weeks gave 1,174 PROP windows → R35 adds 16 weeks (26 in total); the first two added June 2025 weeks had no flight data and were swapped for August 2026 weeks (9d7408f). Data summary committed (a9eb02c, 1a12192). Rulings R1-R32 published (5cdb8d6). | [DS], [R33-R35], [git] |
| 2 Dec (Wed) | Tasks 14-17 (features + HGB baseline, evaluation, detector/`predict`, CNN) with azimuth fixes (R36) and noise-density switch (R37); 5 week-grouped folds (R38). Task 18 (CV, transfer, final training) implemented, reviewed, two hardening rounds (18b-1, 18b-2), final fix wave (R39-R42, 9b9d81a), merged. First real CV runs on the 3 km core (baseline, CNN). IAV meeting transcript (c80e761, 17:49) → R43 5 km core; implemented and reviewed (a88341e…034b97e), merged 20:19. R43 rerun started 19:12. Three-type research workflow launched (8 agents). | [git], [R36-R43], [L Task 18 entries] |
| 3 Dec (Thu) | R43 rerun finished 05:06 (CV, final bundles, 8 transfers) → R44 (d4ad436). Research harness merged 02:14 (a61efaf). X0 09:18-10:36 (harness check G0b passed). X3 seeds 1-2 done 11:59. Stage 0 tools built and reviewed. Coarse threshold grid found to leave FA budget unused → R45 (0ad671b, 4989e87, de2adef), rerun finished 17:03 → R46 (336d7b0). Stage 0 analyses X1, X2, X4 on val days (complete 23:05). | [L 2026-12-03], [R44-R46] |
| 4 Dec (Fri) | Seeds 3-4 and noise bar (done 14:17). X5 passes W-screen. R47 registered 14:24 (dab4d0c); W-final read 14:47 → X5 fails (R48, 0967346). R49: X9/X10 skipped (8deb962). | [L 2026-12-04], [R47-R49] |
| 5-6 Dec | No commit, no ledger entry. | [git], [L] |
| 7 Dec (Mon) | R50: SCITAS cluster allowed (4730827, 11:25). CRNN design (120 s, then limited to 20 s), detection curve and Platt calibration added, plan (3cb5a5d, 18:42). CRNN plan Tasks 1-5 built by agent workflows 19:05-20:48 (two network failures); whole-branch review fix c0aa2df 21:01 (R51). x20_crnn fold 0 started (ledger time 23:54). | [git], [R50-R51], [L "2026-12-08" entries, see §9 conflict] |
| 8 Dec (Tue) | x20 variants done 02:44; W-screen → R52 (a5fd31c 02:52); W-final → CRNN fails (R53, 240706f 08:47). Bundles Platt-calibrated, detection curves written (09:11). R54: three study weeks added (602124e 09:18); part 1 download 09:21-09:50; May val day moved (5d178a0). Task 20 code merged (e922293 10:23). Part 2 moved to Kuma (~10:50). False-alarm analyses (profile, review pack, per-station threshold, flight-data attribution, airport axis). Hard-negatives/motion design (1b69955…6ed1523), plan (ab7970d), implementation, R55/R55a, merged 40503be 14:01. Kuma stage 1 (jobs 5234382 failed, 5234486 cancelled, 5234935 done 18:55); torch rebuilt for CUDA 12.6 (19:08); stage 2 submitted (5239561). | [git], [R52-R55a], [L 2026-12-08] |
| 9 Dec (Wed) | Stage 2 done 01:56 (read 10:10). Stage 3 (x22 arms) on hold; this record requested. | [L 2026-12-09] |

---

## 2. Data and preprocessing

### 2.1 Stations and signal

| Item | Value | Source |
|---|---|---|
| ACRAS1-8 (Sauverny) | 46.3084315 N, 6.13360817 E, 460.8 m | [config] |
| ACRAS2-8 (Tannay) | 46.307697223 N, 6.182436939 E, 390.3532 m | [config] |
| Distance between stations | 3.7 km [rp §7]; 3.8 km [plan T18] | both |
| Airport geometry | ACRAS2 ~1.6 km from the runway-22 approach path; ACRAS1 ~8 km from the airport | [spec 3.3] |
| Band | 0.5-800 Hz, processed `sonic-data` (1 s spectra + direction of arrival), 1 record/s | [spec 1, 3.4] |
| Direction arrays | LF azimuth 180 bins x 2° (true north, clockwise), LF elevation 45 bins x 2° (0-88°); small integer counts 0-52; VLF direction unusable | [spec 3.4], [plan T13] |
| Background | Tannay 10-20 dB louder than Sauverny by day [spec 3.4]; ~7 dB over 35-650 Hz, 24 dB at 35-80 Hz, 21 dB at 400-650 Hz [rp §2]; Sauverny heating source ~240°, ~32° elevation, Sep-Apr | as cited |
| VLF | all zeros June to early August 2025 at both stations (17-25 % of passes) | [rp §2] |
| Flight data start | 2025-06-15 20:00 UTC, fixed | [R35], [DS] |

### 2.2 Study weeks, val, eval and robustness days

| Version | Date | Summer weeks (Mondays) | Winter weeks | Weeks | Source |
|---|---|---|---|---|---|
| Plan | 26 Nov | 2025-08-11, 08-18, 08-25, 2026-07-13, 07-20 | 2026-01-12, 01-19, 01-26, 02-02, 02-09 | 10 | [plan T1] |
| R35 (rejected draft) | 1 Dec | incl. 2025-06-02, 06-09 | | | [git 9d7408f]: no flight data before 2025-06-15 → replaced by 2026-08-03, 08-10 |
| R35 | 1 Dec | + 2025-06-16, 06-23, 07-07, 07-21, 07-28, 08-04, 2026-08-03, 08-10 | + 2025-10-13, 11-10, 11-24, 12-08, 12-22, 12-29, 2026-01-05, 03-16 | 26 (13 + 13) | [R35] |
| R54 | 8 Dec | + 2026-05-25 | + 2026-04-13, 2026-09-14 | 29 (14 + 15) | [R54], [config] |

- Why R35: 10 weeks gave 1,174 PROP windows, under the 3,000 target [R35].
- Why R54: supervisors had been told "one week per month across all 12 months"; the 26 weeks covered 9 months (none in April, May, September). User decisions "keep HGB, add the 3 months after Task 20", then "1 and 2 now" and "A" (add now; Task 20 once, afterwards) [R54].
- Season = summer if month in 5-8, so 2026-04-13 and 2026-09-14 are winter weeks, 2026-05-25 a summer week [config], [R54].
- Val days: one continuous day per study week (Wed or Sat), 29 after R54; list in [config]. R54 new val days 2026-04-15, 2026-05-30 (the Wednesday 05-27 failed at both stations), 2026-09-16 [config], [git 5d178a0].
- Eval days: 2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21. Robustness days: 2026-07-29, 2026-08-01 (Tannay fault) [R34]. Plan had 2026-07-29 and 08-01 as eval days [plan T1].

**Failing val station-days (`acras quality` exit 1)**

| Stage | Count | Days | Source |
|---|---|---|---|
| R34 + R35 (26 weeks) | 14 | listed in [DS] Quality gate table | [DS], [R34], [R35] |
| After R54 part 1 | 18 | the 14 above + ACRAS1-8 2026-05-30 (coverage 91.1 %); ACRAS2-8 2026-05-30 (fault), 2026-04-15 (fault), 2026-09-16 (coverage 95.1 %) | [kuma/quality2.log] |
| Replaced, also failing | | 2026-05-27: ACRAS1-8 91.8 %, ACRAS2-8 fault → Saturday 2026-05-30, which also fails at both; accepted as R35 did | [kuma/quality.log], [L 2026-12-08] |

**Study station-days dropped (fault) and labelled**

| Version | ACRAS1-8 | ACRAS2-8 | Source |
|---|---|---|---|
| 26 weeks: dropped | 14 (all of 2025-06-16 to 06-29) | 34 (5 in 2025-06, 3 in 2025-08, 3 in 2025-12, 1 in 2026-03, 8 in 2026-07, all 14 of 2026-08) | [DS] |
| 26 weeks: labelled | 168 | 148 | [DS] |
| R54 new weeks | all 21 days labelled | April: 1 day labelled (6 days fault); May: 0 (7 fault); September: 5 of 7 labelled (2026-09-18 and 09-20 dropped by the fault check, fault = True [kuma quality.parquet, checked 2026-12-08]; 10 empty ACRAS2-8 sound responses 2026-09-14 13:18 to 09-17 18:35 UTC) | [L 2026-12-08 19:00], [kuma/download_sound.log] |
| 29 weeks: labelled | 189 | 154 (343 station-days in all) | [kuma/snapshot_after_s2/label_seconds.csv] (seconds / 86,400), [L 2026-12-08 15:36] |

### 2.3 Downloads

| Item | 26 weeks (1 Dec) | R54 addition (8 Dec) | Source |
|---|---|---|---|
| Flights | 271 MB on disk | 3 x 192 h, 0 failed (165-190 s each) | [DS], [kuma/flights_*.log], [kuma/part1.out] |
| Meteo | 2.2 MB | 3 x 8 days, 0 failed | [DS], [kuma/meteo_*.log] |
| Sound slots planned | 7,756 (prop 1,522.5 h, other 521.5 h, none 716.5 h) | 8,620 total (prop 1,698.8 h, other 579.1 h, none 798.8 h; estimate "about 9.8 GB"); 864 new slots downloaded in 870 s, 0 failed, 10 empty | [DS], [kuma/plan_slots.log], [kuma/download_sound.log] |
| Sound on disk | 12 GB | not recorded | [DS] |
| Whole-day files | 64 (32 days x 2 stations) | 6 + 2 (05-30 retry) | [DS], [kuma/download_eval*.log] |
| Errors | 0 `ERROR` lines; 188 empty sound requests (mostly ACRAS1-8 July 2025) | 0 | [DS], [kuma/download_sound.log] |

### 2.4 Flight passes

- 26 weeks (182 study days): all passes ACRAS1-8 167,049 / ACRAS2-8 169,411; airborne PROP 6,311 / 6,411; PROP within 3 km 524 / 1,711; JET/HELI within 3 km 3,428 / 40,676; close PROP passes over both stations 12.3 per study day (runbook expectation 8-10) [DS].
- R54: `build-passes` wrote 390,256 passes (both stations) in 74 s [kuma/build_passes.log], [kuma/part1.out].
- Research inventory (26 weeks, ≥ 15° at CPA, airborne): PROP 2,123 (≤ 3 km) / 2,873 (≤ 5 km); JET 43,649 / 53,494 (26,941 with sound at CPA); HELI 153 / 159; PROP airframes 367, PC12 52 % of passes; Tannay holds 81 % of JET within 5 km, Sauverny 81 % of HELI [rp §2, §7].
- Pass-level separability probe (isolated passes ≤ 3 km, 21 s around CPA): macro-F1 0.950; PROP-vs-JET AUC 0.990 (3 classes) / 0.989 (binary); 3-5 km PROP-vs-JET AUC 0.982; top feature prominence of the strongest 35-200 Hz line [rp §2], [L 2026-12-03].

### 2.5 Quality gate

| Rule | Value | Source |
|---|---|---|
| Fault flag | median over night seconds (00-04 UTC) of the energy-mean level in 400-800 Hz above −95 dB | [R10], [config] |
| Completeness (eval/val) | before R33: 24 complete hours; from R33: ≥ 99 % of expected seconds (`min_day_coverage`) | [R7], [R33] |
| Why R33 | ACRAS1-8 never reached 24 complete hours on any of 27 (later 29) whole days scanned; 2-5 dropouts of 2-6 min per day (99.4-99.9 % present) | [R33], [DS] |
| Study days | `select_days` drops only `fault == True` station-days | [R7] |
| Fault findings | ACRAS1-8 June 2025: narrowband tones 405-460 Hz near −60 dB; ACRAS2-8 flagged every day 2026-08-03 to 08-16; borderline ACRAS2-8 flags 2025-12-24, 12-31, 2026-03-18 | [DS] |

### 2.6 Delay calibration and audibility

| Version | `delta_s` ACRAS1-8 / ACRAS2-8 | Fit passes | Inaudible passes | Source |
|---|---|---|---|---|
| Configured prior | −2.0 / −1.0 s (audit) | | | [plan T1], [spec 6.4] |
| Pre-R43 (3 km check) | −1.0 / −1.0 | 2,650 / 21,449 | 246 | [DS] |
| R43 (5 km core, 3 Dec) | −1.0 / −1.0 (byte-identical fit) | 2,650 / 21,449 | 1,533 (1,272 / 261) | [DS], [R43] |
| R54 stage 1 (8 Dec) | −1.0 / −1.0 | 2,853 / 22,246 | 1,703 (old weeks 1,274 / 262; new weeks +153 / +14) | [kuma/snapshot_after_s1], [kuma/compare_s1.py output] |

- Delay fit: PROP/JET passes and seconds within `calib_km` = 3 km; fallback false at both stations [R43], [DS].
- Audibility rule (R43 final, 034b97e): every PROP pass whose 1 s track enters the 5 km core; 10 agreeing seconds (azimuth within 10°, or elevation/level when overhead ≥ 60°) out of 90 s centred on CPA; seconds in a noise-map background cell (density ≥ 1e-3) left out. Chance-audible on synthetic mute passes 2.5-4.0 % (60 m/s) and 1.0-3.5 % (40 m/s), 1 to 4.9 km; pre-R43 rule 3.0 % and 28.5 % at 1 km [R43].
- Audibility flag cleans training labels only; evaluation truth is geometric [spec 6.9], [rp §2 code fact 2].

### 2.7 Labels

**Classes:** 0 NONE, 1 PROP, 2 OTHER (JET or HELI), 3 UNSURE (excluded from training) [rb §5], [spec 6.5].

| Parameter | Plan (26 Nov) | R43 (2 Dec) onward | Source |
|---|---|---|---|
| Core radius | 3 km, all classes | PROP 5, JET 5, HELI 3 km; no other class makes a core second | [plan T1], [R43] |
| Outer radius | PROP 5, HELI 5, JET/OTHER/UNKNOWN 10 km | PROP 7 km; others unchanged | [plan T1], [R43] |
| Ground outer radius | 5 km | unchanged | [R43] |
| Elevation cut-off | 15° | unchanged | [config] |
| Margin | 10 s | unchanged | [config] |
| Truth PROP arrival radius | 10 km | unchanged | [R43] |
| Slot / fit radii (pinned) | | `slot_prop_km` 5, `slot_other_km` 3, `calib_km` 3 | [R43] |

- Why R43: IAV meeting transcript (c80e761): "travailler sur des signaux à moins de 5 kilomètres … Au-delà, le rapport signal-bruit est trop mauvais", "Pour les jets, c'est 5 kilomètres. Pour les hélicoptères, il faudrait peut-être descendre à 2, 3."; user ruling 2026-12-02 "5 km training radius" [R43]. Earlier audit: props audible to ~2.6 km, not at ≥ 3.7 km (set the first 3 km core) [spec 6.5].
- Rule changes: PROP needs core + elevation ≥ cut-off + pass audible [spec 6.5]; OTHER requires no PROP and no UNKNOWN in `near` (R26); OTHER blocked near other-class aircraft (4b94382); PROP with NaN altitude and UNKNOWN with valid altitude → UNSURE (R24); class from `passes.parquet` (R19); `truth_passes` keeps airborne PROP/JET/HELI only (R16).
- Sweep veto: overhead sweeping source (LF peak above cut-off, off the noise map, azimuth moving 0.3-8 °/s, residual ≤ 5°, peak ≥ 10, 20 s window) turns NONE into UNSURE, dilated by `margin_s` (R28); `label` runs twice (before and after noise maps) [rb §5], [config].
- PROP training seconds need no JET, UNKNOWN or OTHER within 10 km (training never sees PROP with a jet) [rp §2 code fact 3].

**Label seconds per version**

| Version | Station | NONE | PROP | OTHER | UNSURE | Source |
|---|---|---|---|---|---|---|
| 26 weeks, 3 km core | ACRAS1-8 / ACRAS2-8 | | 3,396 / 16,674 | 31,682 / 1,161,418 | | [DS] |
| 26 weeks, 5 km core | ACRAS1-8 | 6,776,364 (46.7 %) | 12,232 (0.1 %) | 1,806,604 (12.4 %) | 5,920,000 (40.8 %) | [DS] |
| | ACRAS2-8 | 5,956,692 (46.6 %) | 35,957 (0.3 %) | 2,911,681 (22.8 %) | 3,882,870 (30.4 %) | [DS] |
| 29 weeks (R54) | ACRAS1-8 | 7,654,597 (46.9 %) | 13,821 (0.1 %) | 2,006,595 (12.3 %) | 6,654,587 (40.8 %) | [kuma/snapshot_after_s2/label_seconds.csv] |
| | ACRAS2-8 | 6,201,072 (46.6 %) | 37,970 (0.3 %) | 3,024,171 (22.7 %) | 4,042,387 (30.4 %) | same |

- R54 effect on the 26 old weeks: every class within 0.2 %; one station-week moved > 5 %: ACRAS2-8 2025-12-08 PROP 450 → 391 s. New weeks add PROP 1,589 s (ACRAS1-8) and 2,072 s (ACRAS2-8), +7.6 % in total [kuma/compare_s1.py output], [L 2026-12-08 19:00].
- New-week PROP seconds: ACRAS1-8 348 (Apr), 863 (May), 378 (Sep), old-week median 521; ACRAS2-8 269 (Apr, 1 day), 1,803 (Sep, 5 days), old-week median 1,324.5 [kuma/compare_s1.py output].
- Unsure share higher at ACRAS1-8 than ACRAS2-8 (reverse of runbook expectation) [DS deviation 1].

### 2.8 Sound preprocessing and inputs

| Item | Value | Source |
|---|---|---|
| Hum removal | per frequency, running median over the past 600 s (step 10 s, ≥ 60 s history), past data only; no fixed notches | [spec 6.6], [config] |
| Spectrum columns | LF 35-650 Hz in 5 Hz bins + VLF 0-40 Hz in 1 Hz bins = 163 | [config], [plan T13/T17] |
| Direction input | azimuth 180 + elevation 45 = 225 channels per second; no absolute bearing: CNN/CRNN rotate each window so the first peaked second's tie-aware azimuth peak sits at bin 0; baseline uses only azimuth spread and slope | [R36] |
| Noise density `nd` | density of the station-season noise map at each second's peak; off for the headline model (`use_noise_density = False`) | [R37] |
| HGB features | 20: band mean/max of last 10 s for 35-80, 80-150, 150-250, 250-400, 400-650 Hz and VLF; tonality; spectral flux; elevation peak mean/std; azimuth circular std and slope; peak strength; noise density | [plan T14], [rp §3] |

### 2.9 Noise maps

- Per station and season, 2-D histogram (azimuth x elevation) of LF peaks over NONE seconds [spec 6.6]. R43 build: 4 maps, 718,610 to 1,154,580 background seconds each [DS]. R54 build: 319 s on Kuma; ACRAS1-8 summer 929,249 / winter 1,326,335, ACRAS2-8 summer 718,355 / winter 1,091,141 background seconds [kuma/logs/03_noise_maps.log].
- In CV, each fold builds its maps from NONE seconds of its training groups only (they also feed the sweep mask) [R39].

### 2.10 Training windows

| Setting | Value | Source |
|---|---|---|
| Window | 20 s ending at the labelled second (no future seconds) | [spec 6.7], [config] |
| Validity | all 20 s present and all with hum history (`hum_ok`) | [R30] |
| Stride | PROP and OTHER ends every 5 s | [config], [plan T13] |
| Quotas per station-week | NONE = min(5 x #PROP, candidates); OTHER = min(2 x #PROP, candidates); allocated to days by candidates, per-day RNG | [R32] (replaced R31) |
| Slots | prop slots for PROP passes ≤ 5 km ± 90 s; 8 other slots/day (JET/HELI ≤ 3 km); 12 none slots/day of 300 s; 600 s hum lead-in | [config], [R43], [R4] |
| Augmentation | time-reversed copy of every training window (never early-stopping, threshold or test data) | [R40] |
| Storage | float16 `.npz` per station-week; 48 files, 1.1 GB (R43 build) | [DS] |

**Window counts per version**

| Version | Date | ACRAS1-8 PROP | ACRAS2-8 PROP | PROP total | All windows (NONE / PROP / OTHER) | Source |
|---|---|---|---|---|---|---|
| 10 weeks, 3 km | 1 Dec | | | 1,174 | | [R35] |
| 26 weeks, 3 km | 1 Dec | | | 3,932 (466 MB) | | [DS] |
| 26 weeks, 5 km (R43) | 3 Dec | 2,231 | 7,110 | 9,341 | 74,728 (46,705 / 9,341 / 18,682) | [DS] |
| 29 weeks (R54) | 9 Dec | 2,549 | 7,444 | 9,993 | 79,944 (49,965 / 9,993 / 19,986) | [kuma/snapshot_after_s2/windows.csv] |

- R54 old weeks unchanged except ACRAS2-8 2025-12-08 (PROP 93 → 81, NONE 465 → 405, OTHER 186 → 162: the one inaudible change) [kuma/snapshot_*/windows.csv], [L 2026-12-09].
- R54 new-week PROP windows: ACRAS1-8 72 (Apr), 170 (May), 76 (Sep); ACRAS2-8 53 (Apr), 293 (Sep) [kuma/snapshot_after_s2/windows.csv].

**PROP windows per CV group**

| Group | 26 weeks, R38 grouping (R43 build) | 26-week build counted under R54 grouping | 29 weeks (R54) |
|---|---|---|---|
| 0 | 2,858 | 2,568 | 2,568 |
| 1 | 1,778 | 2,065 | 2,065 |
| 2 | 2,572 | 2,564 | 2,564 |
| 3 | 796 | 927 | 1,040 |
| 4 | 1,337 | 1,217 | 1,756 |
| Source | [DS] | [kuma/snapshot_before/windows.csv] (snapshot script applies the R54 `week_groups`) | [kuma/snapshot_after_s2/windows.csv] |

---

## 3. Evaluation protocol

### 3.1 Folds

- 5 groups; within each season, study weeks in date order go round-robin to groups 0-4 [R38]. Fold k: test group k, val group (k + 1) mod 5, training = the other 3 [src/acras/dataset.py `fold_split`].
- Why R38 (replaced R35's 13 folds): 13 summer/winter pairs gave test groups of 88-597 PROP windows and threshold groups of 2-4 usable val station-days; round-robin gives 352-1,177 and 6-10 [R38].
- Groups, 26 weeks: listed in [DS]. Groups, 29 weeks: 0 = 2025-06-16, 08-04, 10-13, 12-29, 2026-02-02, 07-13; 1 = 2025-06-23, 08-11, 11-10, 2026-01-05, 02-09, 07-20; 2 = 2025-07-07, 08-18, 11-24, 2026-01-12, 03-16, 08-03; 3 = 2025-07-21, 08-25, 12-08, 2026-01-19, 04-13, 08-10; 4 = 2025-07-28, 12-22, 2026-01-26, 05-25, 09-14. The May week shifts the four 2026 summer weeks by one group [kuma/snapshot_after_s2/windows.csv], [R54].
- Per fold: training windows from 3 groups, early stopping on the val group's windows, threshold on the val group's continuous val days, metrics on the test group's slots (prop, other, none) [plan T18].
- Final model: train groups 0-3, group 4 for early stopping and threshold [plan T18].

### 3.2 Threshold rule

| Item | Value | Source |
|---|---|---|
| Cap | ≤ 1.0 FA/h, daytime only (06:00-22:00 UTC), on continuous val days of the val group | [spec 6.8], [config], [L Task 18 ⚠️ items] |
| FA counted | `false_alarm` + `wrong_type` rows | [rp §2 code fact 1] |
| Coarse search (to R44) | 200 score-quantile candidates (q 0.5-0.9999), scanned high to low, stop at first exceed | [R23], [R45] |
| Refined search (R45, from 3 Dec) | + 50 values between last pass and first fail, 2 rounds; float32 snapping; Python-float comparison | [R45] |
| Why R45 | coarse grid used ~63 % of the CNN's 1 FA/h budget on val (~37 % CNN / 26 % HGB unused), ~0.05 recall left | [R45], [L 2026-12-03] |
| CV FA/h | measured on test-slot seconds, not continuous days; continuous FA/h comes from held-out days | [plan T18], [R46] |

### 3.3 Events, matching and metrics

| Item | Value | Source |
|---|---|---|
| Events | runs of scores ≥ threshold; merged over gaps ≤ 5 s; min length 3 s; match tolerance ± 10 s | [config] |
| Outcomes | hit, hit_at_range (PROP at 5-10 km), wrong_type (JET/HELI), untracked (sweep source, no ADS-B), false_alarm | [spec 6.9] |
| recall_core | scorable airborne PROP passes with CPA ≤ 5 km and ≥ 15°; hit = an event touching the pass's 10 km arrival interval ± 10 s; ≥ 50 % of seconds scorable | [spec 6.9], [config], [rp §5] |
| Bands | 0-3 / 3-5 / 5-10 km (R43); band columns count every scorable PROP pass in the band, any elevation | [R43], [src/acras/evaluate.py `_band_counts`] |
| Precision | worst (untracked counted as false) and likely (untracked excluded) | [spec 6.9] |
| Intervals | Wilson 95 % (recall), Poisson 95 % (FA/h); rows per fold, `mean`, `std`, `pooled` | [R42] |
| Truth | ADS-B geometry only, never the audible flag | [spec 6.9] |

### 3.4 Research protocol (stage 0 onward)

| Item | Value | Source |
|---|---|---|
| Causal-hit recall | event overlaps [CPA_sound − 15 s, CPA_sound + 20 s + 15 s] | [rp §5] |
| Audible-only recall | inaudible core passes removed from truth | [rp §5] |
| Chance-hit rate | hits after the local time shift of the G1 null | [rp §5] |
| Paired statistics | two-level cluster bootstrap (weeks, then flights), threshold re-chosen per replicate, 2,000 replicates; McNemar descriptive | [rp §5] |
| Seed noise S | 2 x SD over 5 seeds | [rp §5], [R47] |
| W-screen (val) | recall_core and causal recall both up ≥ 0.01; no station down > 0.03 (R55 adds the airport-path guard) | [rp §5], [R55] |
| W-final (test, once) | all six on both recalls: pooled change ≥ max(0.02, S); Holm bootstrap p < 0.05; cluster CI excludes 0; ≥ 0 in ≥ 4 of 5 folds; pooled FA/h (all hours and daytime) ≤ reference's Poisson upper bound; no station loses > 0.03 | [rp §6], [R52] |
| Sealing | test-fold readouts of non-`x0_` runs written under `sealed/`, read only with `--unseal` after registration | [rp §5], [git a0a4f4f] |
| Harness check G0b | X0 HGB must reproduce `cv_baseline.csv` exactly; X0 CNN within 0.02 | [rp §6] |

### 3.5 Held-out evaluation (Task 20, run 10 Dec, results §4.13)

- `evaluate-days` on eval days and robustness days, rows per station x day x period; day/night partition: passes by CPA, events by start (4bf1b7e); runs once (refuses rerun without `--force`) [plan T20], [git 4bf1b7e], [L 2026-12-08].
- Headline held-out numbers at the validation threshold; "recall at 1 FA/h read off the held-out curve" reported separately [plan T20].

### 3.6 Detection curve and readable scores

- Curve: recall_core (%) against false alarms per 24 h (1 to 1000, log), pooled over folds; per level each fold keeps the last candidate before its FA/day first exceeds the level (R51 (3); replaced "lowest candidate at or under the level", because event merging makes FA non-monotone in the threshold) [R51], [crnn-spec §8].
- Platt scaling (logistic fit on the model logit of "second inside a core PROP pass", on the threshold days), applied in `predict` only; events, thresholds and metrics stay on raw scores (R51 (1): a float32 calibrated score can tie with the calibrated threshold) [R51].

---

## 4. Training runs and readouts

### 4.1 Cross-validation runs (`acras cv`), pooled over 5 folds

All on test-group slots; thresholds on val days. "FA" = false_alarm + wrong_type.

| # | Date | Model | Data | Threshold | Mean recall ± SD | Mean FA/h ± SD | Pooled recall (hits / core) [95 %] | Pooled FA/h [95 %] | FA (wrong_type) | Untracked | Hit at range | Mean precision worst / likely | Code | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 Dec | HGB | 26 w, 3 km | coarse | 0.685 ± 0.102 | 0.67 ± 0.34 | 0.687 (1,180 / 1,717), no CI row | 0.67 (1,450 / 2,176 h) | 1,450 (1,171) | 46 | 1,107 | 0.648 / 0.655 | e6d9a7f | [R42], [res/r3km_core/cv_baseline.csv] |
| 2 | 2 Dec | CNN | 26 w, 3 km | coarse | 0.886 ± 0.040 | 0.58 ± 0.18 | 0.883 (1,516 / 1,717) [0.867, 0.897] | 0.56 [0.53, 0.59] | 1,218 (1,044) | 26 | 1,475 | 0.721 / 0.725 | after fix wave (9b9d81a) | [L 2026-12-02], [res/r3km_core/cv_cnn.csv] |
| 3 | 3 Dec | HGB | 26 w, 5 km | coarse | 0.676 ± 0.061 | 0.76 ± 0.19 | 0.678 (1,577 / 2,326) [0.659, 0.697] | 0.74 [0.70, 0.77] | 1,605 (1,395) | 63 | 762 | 0.615 / 0.624 | 034b97e | [R44], [res/coarse_threshold/cv_baseline.csv] |
| 4 | 3 Dec | CNN | 26 w, 5 km | coarse | 0.778 ± 0.031 | 0.56 ± 0.10 | 0.781 (1,816 / 2,326) [0.763, 0.797] | 0.55 [0.52, 0.58] | 1,197 (1,063) | 30 | 889 | 0.715 / 0.720 | 034b97e | [R44], [res/coarse_threshold/cv_cnn.csv] |
| 5 | 3 Dec | HGB | 26 w, 5 km | refined | 0.709 ± 0.065 | 1.06 ± 0.18 | 0.715 (1,663 / 2,326) [0.696, 0.733] | 1.05 [1.01, 1.09] | 2,282 (1,978) | 84 | 856 | 0.554 / 0.563 | de2adef | [R46], [res/_before_r54/cv_baseline.csv] |
| 6 | 3 Dec | CNN | 26 w, 5 km | refined | 0.844 ± 0.026 | 0.86 ± 0.12 | 0.847 (1,971 / 2,326) [0.832, 0.861] | 0.86 [0.82, 0.90] | 1,864 (1,664) | 30 | 978 | 0.649 / 0.652 | de2adef | [R46], [res/_before_r54/cv_cnn.csv] |
| 7 | 9 Dec | HGB | 29 w, 5 km | refined | 0.730 ± 0.054 | 1.05 ± 0.17 | 0.732 (1,817 / 2,483) [0.714, 0.749] | 1.055 [1.015, 1.098] | 2,491 (2,155) | 86 | 1,020 | 0.569 / 0.577 | 40503be (Kuma) | [kuma/s2/cv_baseline.csv] |
| 8 | 9 Dec | CNN | 29 w, 5 km | refined | 0.867 ± 0.023 | 0.90 ± 0.22 | 0.869 (2,157 / 2,483) [0.855, 0.881] | 0.907 [0.869, 0.946] | 2,140 (1,916) | 35 | 1,182 | 0.655 / 0.659 | 40503be (Kuma, torch 2.14.1+cu126) | [kuma/s2/cv_cnn.csv], [L 2026-12-09] |

- Scored test-slot hours: 2,175.66 h (26 weeks), 2,360.22 h (29 weeks) [res/…/cv_*.csv], [kuma/s2/cv_*.csv].
- Runs 1-2 (3 km) and 3-8 (5 km) count different core passes and are not comparable [R43], [R44]. Runs 1-2 archived in `results/r3km_core`; runs 3-4 in `results/coarse_threshold` and `results/_before_r45` (identical files); runs 5-6 in `results/_before_r54` [L 2026-12-02/03], [R46], [L 2026-12-08 R54].
- R45 per-fold change: CNN +0.04 to +0.09, HGB +0.02 to +0.09; test-slot FA/h CNN 0.55 → 0.86, HGB 0.74 → 1.05 [R46].
- R54 vs R46: CNN pooled 0.847 → 0.869, FA/h 0.857 → 0.907, every fold up (+0.004 to +0.055); HGB 0.715 → 0.732, FA/h 1.049 → 1.055 [L 2026-12-09]. Fold groups differ between the two (§3.1).
- Energy reference model (`EnergyModel`, plan T14): no CV table in `results/`, no run in the ledger.

### 4.2 Per fold: recall_core / FA/h (threshold)

| Fold | CNN 3 km coarse | CNN 5 km coarse | CNN 5 km refined | CNN R54 | HGB 3 km coarse | HGB 5 km coarse | HGB 5 km refined | HGB R54 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.921 / 0.46 (0.9957) | 0.789 / 0.46 (0.9984) | 0.833 / 0.64 (0.9974) | 0.846 / 0.74 (0.9875) | 0.829 / 0.95 (0.9252) | 0.762 / 0.71 (0.9671) | 0.783 / 0.89 (0.9613) | 0.782 / 1.25 (0.9498) |
| 1 | 0.835 / 0.56 (0.9642) | 0.753 / 0.61 (0.9921) | 0.844 / 0.95 (0.9827) | 0.872 / 0.70 (0.9816) | 0.544 / 0.37 (0.9658) | 0.648 / 0.76 (0.9557) | 0.677 / 0.98 (0.9475) | 0.716 / 0.87 (0.9467) |
| 2 | 0.850 / 0.41 (0.9146) | 0.821 / 0.48 (0.9889) | 0.889 / 0.95 (0.9681) | 0.893 / 1.25 (0.9945) | 0.695 / 0.66 (0.9482) | 0.663 / 0.51 (0.9639) | 0.748 / 1.14 (0.9372) | 0.756 / 1.14 (0.9389) |
| 3 | 0.920 / 0.86 (0.9621) | 0.742 / 0.56 (0.9871) | 0.830 / 0.87 (0.9777) | 0.885 / 0.92 (0.9871) | 0.664 / 1.06 (0.9148) | 0.602 / 0.78 (0.9468) | 0.617 / 0.93 (0.9395) | 0.644 / 0.88 (0.9501) |
| 4 | 0.902 / 0.63 (0.9315) | 0.784 / 0.69 (0.9881) | 0.827 / 0.87 (0.9798) | 0.841 / 0.89 (0.9930) | 0.694 / 0.30 (0.9694) | 0.705 / 1.05 (0.9451) | 0.722 / 1.34 (0.9360) | 0.753 / 1.12 (0.9362) |
| Core passes per fold | 380 / 364 / 407 / 301 / 265 | 526 / 474 / 575 / 399 / 352 | same | 531 / 500 / 587 / 469 / 396 | as CNN | as CNN | as CNN | as CNN |

Sources: [res/r3km_core/cv_*.csv], [res/coarse_threshold/cv_*.csv], [res/_before_r54/cv_*.csv], [kuma/s2/cv_*.csv].
3 km baseline val-hours for folds 0-2: 143 / 173 / 119 scored val h; 46 "no sound" slot warnings (ACRAS1-8 silent July 2025) [L Real CV baseline].

### 4.3 Transfer runs (`acras transfer`), 26 weeks, 5 km core, coarse thresholds

Run 3 Dec in the R43 chain; not rerun after R45 or R54 (`_before_r54` copies are identical to `coarse_threshold`) [L 2026-12-03 05:06], [res/coarse_threshold/transfer_*.csv], [res/_before_r54/transfer_*.csv].

| Train → test | CNN pooled recall [95 %] | CNN FA/h [95 %] | HGB pooled recall [95 %] | HGB FA/h [95 %] | Core passes |
|---|---|---|---|---|---|
| summer → winter | 0.661 [0.635, 0.686] | 0.45 [0.41, 0.49] | 0.517 [0.490, 0.545] | 0.37 [0.34, 0.41] | 1,280 |
| winter → summer | 0.836 [0.812, 0.857] | 1.79 [1.71, 1.88] | 0.770 [0.743, 0.794] | 2.24 [2.15, 2.34] | 1,046 |
| ACRAS2-8 → ACRAS1-8 | 0.639 [0.605, 0.673] | 0.45 [0.42, 0.49] | 0.486 [0.451, 0.521] | 0.23 [0.20, 0.26] | 768 |
| ACRAS1-8 → ACRAS2-8 | 0.581 [0.556, 0.605] | 3.31 [3.20, 3.43] | 0.301 [0.279, 0.324] | 0.89 [0.83, 0.95] | 1,558 |

- R44 record: a threshold chosen on the quieter side (winter, Sauverny) overshoots the 1 FA/h cap 2-3x on the busier side [R44].
- CNN ACRAS1-8 → ACRAS2-8 per fold FA/h 1.02, 0.63, 3.50, 5.76, 7.39 [res/coarse_threshold/transfer_cnn_ACRAS1-8_to_ACRAS2-8.csv].

**R54 rerun (29 weeks, refined R45 threshold rule; Kuma jobs 5319051 and 5319052, code 40503be, 14 Dec, 38-45 min per direction)** [artifacts/tables/kuma_r54/transfer_*.csv]

| Train → test | Core passes | CNN pooled recall [95 %] | CNN FA/h [95 %] | HGB pooled recall [95 %] | HGB FA/h [95 %] |
|---|---|---|---|---|---|
| summer → winter | 1,393 | 0.691 [0.667, 0.715] | 0.51 [0.47, 0.55] | 0.569 [0.543, 0.595] | 0.59 [0.55, 0.63] |
| winter → summer | 1,090 | 0.850 [0.827, 0.870] | 2.55 [2.45, 2.65] | 0.793 [0.768, 0.816] | 2.22 [2.12, 2.31] |
| ACRAS2-8 → ACRAS1-8 | 875 | 0.783 [0.754, 0.809] | 0.65 [0.60, 0.69] | 0.539 [0.506, 0.572] | 0.29 [0.26, 0.32] |
| ACRAS1-8 → ACRAS2-8 | 1,608 | 0.733 [0.710, 0.754] | 8.47 [8.30, 8.65] | 0.397 [0.374, 0.422] | 1.66 [1.58, 1.74] |

- Per fold FA/h, CNN winter → summer 4.22, 1.67, 1.80, 1.80, 3.55; CNN ACRAS1-8 → ACRAS2-8 4.84, 1.69, 6.98, 26.46, 5.92 (HGB 1.64, 1.31, 0.93, 1.92, 2.94).
- In-domain reference (CV run 8): CNN 0.869 at 0.907 FA/h. A threshold set on the quieter domain (winter, Sauverny) overshoots the 1 FA/h cap on the busier one (2.5x summer, 8x Tannay for the CNN), as R44 found on 26 weeks; recall drops when training on the busier domain and testing on the quieter one.

### 4.4 Final bundles and calibration

| Date | Data / threshold rule | `models/final` | CNN threshold | HGB threshold | Platt CNN (a, b) → calibrated threshold | Platt HGB (a, b) → calibrated threshold | Code | Source |
|---|---|---|---|---|---|---|---|---|
| 3 Dec | 26 w, 5 km, coarse | CNN (select-final) | 0.99 | not recorded | | | 034b97e | [R44], [L 2026-12-03 05:06] |
| 3 Dec | 26 w, 5 km, refined | CNN | 0.9758 | 0.9441 | | | de2adef | [R46], [L 2026-12-08 09:11] |
| 8 Dec | same bundles, calibrated | CNN | 0.9758 | 0.9441 | (0.806, −5.49) → 0.075 | (1.197, −5.30) → 0.128 | | [L 2026-12-08 09:11] |
| 9 Dec | 29 w, 5 km, refined (Kuma) | CNN (CV means 0.867 vs 0.730) | 0.9642 | 0.9587 | (0.883, −4.652) → 0.149 | (1.195, −5.205) → 0.190 | 40503be | [L 2026-12-09], [kuma/models/final_baseline/meta.json] |

- Archives: coarse-threshold bundles `models/_coarse_threshold`; pre-R54 bundles (final, final_cnn, final_baseline, calibrated) `models/_before_r54`; pre-calibration copy `task6/final_before_calibration` [R46], [L 2026-12-08].
- Final bundles: train groups 0-3, threshold group 4 [plan T18], [R44].

### 4.5 Research harness runs (`python -m acras.research.run`)

| Run | Date | Code / data fingerprint | Settings | Split in table | Pooled recall_core (hits / core) | FA/h | Note | Source |
|---|---|---|---|---|---|---|---|---|
| x0_hgb | 3 Dec 09:18-10:36 (with x0_cnn) | 5c58df9 / a3409b9c61608eb7 | HGB | test | 0.678 (1,577 / 2,326) | 0.738 | reproduces CV run 3 exactly (G0b passed); coarse thresholds | [res/research/x0_hgb.csv], [L 2026-12-03] |
| x0_cnn (seed 0) | 3 Dec | same | CNN | test | 0.781 (1,816 / 2,326) | 0.550 | reproduces CV run 4 exactly; coarse thresholds | [res/research/x0_cnn.csv], [L 2026-12-03] |
| x0_cnn_seed1 | 3 Dec (X3) | 5c58df9 | CNN seed 1 | test | 0.767 (1,785) | 0.521 | coarse | [res/research/x0_cnn_seed1.csv] |
| x0_cnn_seed2 | 3 Dec, done 11:59 | 5c58df9 | CNN seed 2 | test | 0.742 (1,727) | 0.513 | coarse | [res/research/x0_cnn_seed2.csv] |
| x0_cnn_seed3 | 4 Dec | d90ef2d | CNN seed 3 | test | 0.840 (1,955) | 0.807 | code after the R45 merge (threshold rule not stated in the ledger) | [res/research/x0_cnn_seed3.csv] |
| x0_cnn_seed4 | 4 Dec, done 14:17 | d90ef2d | CNN seed 4 | test | 0.815 (1,895) | 0.902 | same | [res/research/x0_cnn_seed4.csv] |
| x20_crnn | 7-8 Dec (laptop) | c0aa2df | GRU hidden 64, unidirectional, encoder 32 ch, dropout 0.1 | val | 0.865 (275 / 318) | 0.839 (daytime 0.994) | W-screen fail | [res/research/x20_crnn.csv], [res/research/stage0/pair_readouts_x0_cnn_x20_crnn_val.csv] |
| x20b_crnn | same | c0aa2df | bidirectional, hidden 64, encoder 32 | val | 0.890 (283 / 318) | 0.817 (0.994) | registered (R52) | [res/research/x20b_crnn.csv], [res/research/stage0/pair_readouts_x0_cnn_x20b_crnn_val.csv] |
| x20c_crnn | same | c0aa2df | bidirectional, hidden 128, encoder 64 | val | 0.896 (285 / 318) | 0.805 (0.994) | W-screen pass, not registered | [res/research/x20c_crnn.csv], [res/research/stage0/pair_readouts_x0_cnn_x20c_crnn_val.csv] |
| x0_cnn (R54) | 9 Dec (Kuma) | git_sha f1b6319 / 550e9bf2279f0b2c | CNN | test | 0.853 (2,117 / 2,483) [0.838, 0.866] | 0.938 [0.900, 0.978] | same config as CV run 8, separate GPU training: 0.016 apart ("GPU run-to-run noise" per ledger) | [kuma/s2/x0_cnn.csv], [L 2026-12-09] |
| x0_hgb (R54) | 9 Dec (Kuma) | same | HGB | test | 0.732 (1,817 / 2,483) | 1.055 | identical to CV run 7 | [kuma/s2/x0_hgb.csv], [L 2026-12-09] |

- Val reference for all stage-0 and CRNN comparisons: x0_cnn seed 0 on val days, 318 core passes, 1,069.25 scored h: recall_core 0.8585, causal 0.8553, FA/h 0.765 (all hours) and 0.991 (daytime, 714 FA / 720.23 h) [res/research/stage0/x4_transforms_x0_cnn_val.csv].
- X3 (3 seeds, test, coarse): seed SD 0.0194, S = 0.039, 3-seed mean 0.764 [L 2026-12-03 11:59]. Caveat recorded: computed on test folds at coarse thresholds from 3 seeds; the plan wanted val and 5 seeds [L 2026-12-03].
- Noise bar (5 seeds, val, refined thresholds): pooled recall_core 0.8585, 0.8648, 0.8616, 0.8491, 0.8522; SD 0.0065; S = 0.013; bar max(0.02, S) = 0.02; per-fold seed spread large (fold 0: 0.740-0.836) [L 2026-12-04 14:17], [R47].
- CRNN laptop times: x20 fold 0 607 s, folds 1-4 2,205 s; x20b 3,116 s; x20c 4,257 s [L 2026-12-08].
- **Noise bar on R54 (Kuma job 5319053, 14 Dec; `research.run --exp x0_cnn --seed 1..4`, 4,785-4,877 s each; descriptive, no decision depends on it)**: pooled val recall_core seeds 0-4 0.857, 0.839, 0.851, 0.863, 0.857 (293, 287, 291, 295, 293 of 342); SD 0.0089, S = 2 SD = 0.018 (26 weeks: 0.013). Pooled test recall_core 0.853, 0.838, 0.839, 0.847, 0.840 (2,117, 2,081, 2,084, 2,103, 2,085 of 2,483), SD 0.0062; test FA/h 0.938, 0.854, 0.836, 0.912, 0.877. The CV run 8 CNN (same settings and seed 0, another GPU training) gave 0.869, above all five; over the six trainings the test mean is 0.848 (SD 0.012). With S = 0.018 the W-final bar max(0.02, S) stays 0.02 [artifacts/tables/kuma_r54/research/x0_cnn_seed*.csv], [kuma logs 34_x0_cnn_seed*.log].
- R54 x0_cnn bands (any elevation): 0-3 km 0.852 (1,611 / 1,891), 3-5 km 0.443 (967 / 2,184), 5-10 km 0.271 (468 / 1,724); x0_hgb 0.708, 0.411, 0.230 [kuma/s2/x0_*.csv].

### 4.6 Stage 0 analyses (val days only, no training; 318 core passes; code d90ef2d / 336d7b0)

**X1 false-alarm attribution and ceilings** [res/research/stage0/x1_*_val.csv], [L 2026-12-03 22:44]

| Quantity | CNN | HGB |
|---|---|---|
| Daytime FA rows (wrong_type / false_alarm / untracked) | 714 (645 / 69 / 6) | 717 (635 / 82 / 11) |
| FA events hitting no PROP (`fa_n_events`); their FA rows | 377; 689 (0.52 events per daytime hour) | 411; 700 |
| Rows by kind: co-hit / multi-pass / pure | 20 / 488 / 137 | 16 / 475 / 144 |
| wrong_type share of daytime FA rows | 0.903 | 0.886 |
| Time-shift null share; excess (null band) | 0.889; +0.018 [−0.004, +0.039] | 0.876; +0.008 [−0.015, +0.033] |
| G1b share (co-hit + multi-pass of wrong_type rows; > 0.30 → tell team) | 0.788 | 0.773 |
| JET/HELI arrival-interval cover of daytime (± tolerance) | 0.786 (0.814) | same |
| FA events per hour: JET core / empty sky; ratio [95 %] | 0.59 / 0.42; 1.39 [1.02, 1.91] | 0.65 / 0.54; 1.20 [0.90, 1.59] |
| Ceiling change in recall_core (causal): U | +0.119 (+0.123) | +0.179 (+0.164) |
| U_core | +0.044 (+0.044) | +0.028 (+0.031) |
| C | +0.047 (+0.047) | +0.041 (+0.041) |
| E | +0.003 (+0.003) | 0.000 (0.000) |
| G1 verdict | "null expected" (U ≥ 0.02, E < max(0.02, S)) | "null expected" |

- Causal tolerance check (CNN val, pooled causal recall): 0 s 0.802, 5 s 0.837, 10 s 0.852, 15 s 0.855, ≥ 20 s 0.859; peak position vs CPA_sound: median +3 s, IQR −4 to +13 s, 5-95 % −20 to +53 s [res/research/stage0/x1_causal_tol_x0_cnn_val.csv], [x1_peaks_x0_cnn_val.csv].
- Earlier smoke values (before the stage-0 review fixes) differ: excess CNN +0.011, HGB +0.025; FA rate ratio by rows/events 1.05 [0.72, 1.53] [L 2026-12-03].

**X2 missed core passes, strata (val)** [res/research/stage0/x2_strata_x0_*_val.csv]

| Stratum | n core | CNN recall_core | CNN share of misses | HGB recall_core |
|---|---|---|---|---|
| All | 318 | 0.858 (45 misses) | 1.00 | 0.764 (75 misses) |
| 0-3 km / 3-5 km | 234 / 84 | 0.859 / 0.857 | 0.73 / 0.27 | 0.756 / 0.786 |
| ACRAS1-8 / ACRAS2-8 | 110 / 208 | 0.918 / 0.827 | 0.20 / 0.80 | 0.918 / 0.683 |
| Summer / winter | 134 / 184 | 0.896 / 0.832 | 0.31 / 0.69 | 0.821 / 0.723 |
| PC12 / DH8D-AT7x / piston single / other | 162 / 77 / 50 / 29 | 0.895 / 0.805 / 0.820 / 0.862 | | 0.827 / 0.649 / 0.720 / 0.793 |
| Elevation 15-30 / 30-45 / 45-60 / 60-90° | 133 / 72 / 67 / 46 | 0.767 / 0.903 / 0.955 / 0.913 | 0.69 / 0.16 / 0.07 / 0.09 | 0.564 / 0.903 / 0.955 / 0.848 |
| Concurrent JET/HELI (≤ 5 km, ± 60 s) yes / no | 169 / 149 | 0.876 / 0.839 | 0.47 / 0.53 | 0.775 / 0.752 |
| VLF-missing period yes / no | 53 / 265 | 0.925 / 0.845 | | 0.811 / 0.755 |
| Audible-only | 292 | 0.863 | | 0.777 |

- An estimate "3-5 km recall ~0.49" made before X2 was refuted (0.857) [L 2026-12-03 22:44].
- Rule M (mixing first if overlapped passes ≥ 0.05 below isolated) [rp §6]: overlapped 0.876 vs isolated 0.839 (CNN); X8 not run; rule-M verdict not written in the ledger.

**X4 score transforms (val)** [res/research/stage0/x4_*_val.csv]

| Model | Transforms tried | Selected | Change recall_core [CI] | Change causal | W-screen |
|---|---|---|---|---|---|
| CNN | mean3/5/10, median5, hyst1/2, min5/8 (causal), cmean5/11 (latency only), at match_tol 10 and 5 s | hyst1 | +0.009 [−0.019, +0.021] | +0.009 | fails (< 0.01) |
| HGB | same | mean3 | +0.000 [−0.024, +0.013] | +0.003 | fails |

**X5 score averaging (val, pooled; reference x0_cnn 0.8585 / 0.8553)** [res/research/stage0/x5_*_val.csv], [L 2026-12-04]

| Pair | Method | recall_core | Change [CI], p_boot | Change causal | Per fold (core) |
|---|---|---|---|---|---|
| CNN + HGB | mean_logit | 0.893 | +0.035 [−0.012, +0.076], p 0.173 (Holm 0.52) | +0.025 | +0.041, +0.035, +0.040, −0.044, +0.078 |
| CNN + HGB | mean_prob | 0.858 | 0.000 [−0.069, +0.066] | −0.009 | |
| CNN + HGB | rank | 0.871 | +0.013 [−0.054, +0.070] | −0.003 | |
| CNN + seed 1 / 2 / 3 / 4 | mean_logit | 0.877 / 0.877 / 0.849 / 0.865 | +0.019 / +0.019 / −0.009 / +0.006 (mean +0.009) | +0.019 / +0.009 / −0.013 / −0.003 | |

- X5 mean_logit (CNN + HGB) val FA/h 0.784 all hours, 0.991 daytime; stations ACRAS1-8 +0.045 / +0.045, ACRAS2-8 +0.029 / +0.014 → passes W-screen [res/research/stage0/x5_average_x0_cnn_x0_hgb_val.csv], [L 2026-12-04 14:17].
- The coordinator first wrote "no lever passes" (W-final criteria applied to val); corrected the next day to "X5 passes W-screen" [L 2026-12-03 23:05], [L 2026-12-04 14:17].

### 4.7 W-screen of the CRNN variants (val, against x0_cnn seed 0) [res/research/stage0/pair_*_val.csv], [R52]

| Variant | recall_core change [CI] | causal change | Per fold (core) | ACRAS1-8 core / causal | ACRAS2-8 core / causal | Val FA/h all hours | W-screen |
|---|---|---|---|---|---|---|---|
| x20_crnn | +0.006 [−0.057, +0.067] | +0.003 | +0.096, −0.012, −0.140, −0.044, +0.078 | +0.036 / +0.036 | −0.010 / −0.014 | 0.839 | fail |
| x20b_crnn | +0.031 [−0.023, +0.080] | +0.031 | +0.027, +0.023, +0.020, 0.000, +0.078 | +0.027 / +0.027 | +0.034 / +0.034 | 0.817 | pass, registered (min 0.031) |
| x20c_crnn | +0.038 [−0.022, +0.087] | +0.028 | +0.055, −0.012, +0.100, −0.022, +0.078 | +0.018 / +0.018 | +0.048 / +0.034 | 0.805 | pass (min 0.028) |

- CNN val FA/h all hours 0.765; daytime 0.99 for all (the rule's target) [R52].

### 4.8 W-final readouts (test folds, once; 2,326 core passes; CNN reference 1,971 / 2,326 = 0.847)

| | X5 mean_logit CNN + HGB (R47 → R48) | x20b_crnn (R52 → R53) |
|---|---|---|
| Date, code | 4 Dec 14:47, stage0 at 336d7b0 | 8 Dec, c0aa2df |
| recall_core | 0.856 (+0.009, CI [−0.014, +0.035], p 0.44) | 0.854 (+0.006, CI [−0.023, +0.034], p 0.73) |
| Causal recall change | +0.009 ([−0.014, +0.036], p 0.47) | +0.004 ([−0.024, +0.034], p 0.81), CRNN 0.843 |
| Per fold | +0.057, −0.015, +0.012, −0.053, +0.031 (3 of 5 ≥ 0) | +0.049, +0.019, −0.038, −0.055, +0.068 (3 of 5) |
| Test FA/h all hours (CNN 0.857 [0.819, 0.897]) | 0.954 | 0.969 |
| Test FA/h daytime (CNN 0.966 [0.922, 1.013]) | 1.063 | 1.081 |
| ACRAS1-8 core / causal | +0.046 / +0.047 | +0.040 / +0.037 |
| ACRAS2-8 core / causal | −0.010 / −0.010 | −0.010 / −0.012 |
| Conditions | 1 fail, 2 fail, 3 fail, 4 fail, 5 fail, 6 pass | 1 fail, 2 fail, 3 fail, 4 fail, 5 fail (both), 6 pass |
| Descriptive rows | mean_prob −0.024, rank −0.017 | |
| Outcome | fails; CNN stays (models/final 0.9758) | fails; CNN stays; CRNN reported as an "other model" |
| Val gain that did not hold | +0.035 on 318 passes | +0.031 on 318 passes |

Sources: [R48], [R53]. Sealed tables under `results/research/stage0/sealed/` (not opened for this record).

### 4.9 Detection-rate against false-alarm curves (26 weeks, 5 km, R51 rule) [res/research/curves/det_*.csv], [L 2026-12-08 09:11]

| Model | Split | Recall % at 1 / 2 / 5 / 10 / 20 / 50 / 100 FA per 24 h | Operating point (threshold rule): recall % @ FA/24 h |
|---|---|---|---|
| HGB (x0_hgb) | val (318 passes, 1,069 h) | 25.8 / 34.6 / 53.1 / 65.1 / 72.0 / 82.1 / 89.0 | 76.4 @ 21.7 |
| CNN (x0_cnn) | val | 32.1 / 38.1 / 59.1 / 76.1 / 84.0 / 93.7 / 96.9 | 85.8 @ 18.4 |
| CRNN (x20b_crnn) | val | 40.3 / 47.2 / 64.2 / 75.8 / 86.2 / 94.3 / 96.5 | 89.0 @ 19.6 |
| HGB | test slots (2,326 passes, 2,176 h) | 24.9 / 33.8 / 47.7 / 56.7 / 66.3 / 77.1 / 84.7 | 71.5 @ 25.2 |
| CNN | test slots | 23.8 / 31.5 / 51.4 / 69.8 / 78.8 / 90.1 / 95.1 | 84.7 @ 20.6 |
| CRNN | test slots | 29.5 / 42.0 / 57.0 / 71.1 / 79.7 / 89.6 / 94.5 | 85.4 @ 23.3 |

- Achieved FA/24 h at each level is below the target (for example CNN test at 10: 8.68) [res/research/curves/det_test.csv]. Test-slot FA/24 h counts slot hours, which are centred on passes [plan T18].

### 4.10 R54 rebuild (Kuma, 8-9 Dec)

**Stage 1** (calibrate, label, noise-maps, calibrate, label; jobs 5234486 + 5234935): delay −1.0 / −1.0 s unchanged; fit passes 2,853 / 22,246; old-week labels within 0.2 %; inaudible as §2.6; new weeks as §2.2 and §2.7 [L 2026-12-08 19:00], [kuma/compare_s1.py output].

**Stage 2** (job 5239561, 6 h 56 min, ended 01:56 on 9 Dec): build-dataset, snapshot, CV HGB and CNN, train-final x2, select-final, calibrate-bundle x3, x0_cnn and x0_hgb, month breakdown [kuma/stage2.sbatch], [L 2026-12-09]. Step times: build-dataset 3,293 s, snapshot 17 s, CV HGB 4,557 s, CV CNN 5,189 s, train-final HGB 472 s and CNN 451 s, select-final 10 s, calibrate-bundle 147-149 s each, x0_cnn 5,063 s, x0_hgb 4,532 s, month breakdown 935 s [kuma/logs/acras-r54-s2-5239561.out]. The CV CNN and x0_cnn have the same settings and seed but are separate GPU trainings: pooled test recall_core 0.869 vs 0.853 (0.016 apart); HGB is deterministic (0.732 both) [kuma/s2]. Results in §4.1 runs 7-8, §4.4, §4.5.

**Month breakdown (R54 x0_cnn and x0_hgb, test folds)** [kuma/s2/month_breakdown_test.csv]

| Month | Core passes | CNN recall_core [95 %] | CNN causal | CNN FA/24 h | HGB recall_core | HGB FA/24 h | New month (R54) |
|---|---|---|---|---|---|---|---|
| Jan | 393 | 0.855 [0.817, 0.886] | 0.845 | 19.4 | 0.626 | 20.0 | |
| Feb | 240 | 0.771 [0.714, 0.819] | 0.754 | 10.6 | 0.621 | 18.2 | |
| Mar | 109 | 0.890 [0.817, 0.936] | 0.890 | 25.1 | 0.826 | 19.0 | |
| Apr | 34 | 0.853 [0.699, 0.936] | 0.853 | 23.0 | 0.765 | 9.0 | yes |
| May | 44 | 0.909 [0.788, 0.964] | 0.864 | 47.2 | 0.909 | 39.5 | yes |
| Jun | 102 | 0.814 [0.727, 0.877] | 0.804 | 12.6 | 0.725 | 50.3 | |
| Jul | 425 | 0.866 [0.830, 0.895] | 0.854 | 25.6 | 0.744 | 27.9 | |
| Aug | 519 | 0.873 [0.841, 0.899] | 0.869 | 29.0 | 0.823 | 31.9 | |
| Sep | 79 | 0.899 [0.813, 0.948] | 0.873 | 30.7 | 0.810 | 37.1 | yes |
| Oct | 124 | 0.960 [0.909, 0.983] | 0.927 | 15.2 | 0.927 | 29.0 | |
| Nov | 204 | 0.779 [0.718, 0.831] | 0.770 | 19.2 | 0.657 | 18.8 | |
| Dec | 210 | 0.843 [0.788, 0.886] | 0.824 | 19.8 | 0.648 | 18.8 | |

- A smoke test of the month-breakdown script on pre-R54 caches failed by design (truth extras against the new passes) [L 2026-12-08, Kuma uv/limits entry].

### 4.12 Stage 3: x22 arms (Kuma, 9-10 Dec)

W-screen on val days, against the R54 `x0_cnn` (342 core passes; code 40503be; jobs 5245390 and 5250845) [kuma_r54/research/stage0/pair_*_val.csv], [R56], [R57]:

| Arm | recall_core (change, 95 % CI, p) | Causal change | Min rule | Per fold (core) | ACRAS1-8 core / causal | ACRAS2-8 core / causal | Airport path 30-150° | W-screen |
|---|---|---|---|---|---|---|---|---|
| x0_cnn (reference) | 0.857 | (0.851) | | | 0.908 | 0.829 | 0.839 (151 / 180) | |
| x22a_cnn_mo | 0.839 (−0.018 [−0.071, +0.021], p 0.32) | −0.023 | −0.023 | −0.014, +0.037, −0.161, 0.000, +0.029 | +0.008 / +0.008 | −0.032 / −0.041 | −0.039 (144) | fail |
| x22d_cnn_nd | 0.851 (−0.006 [−0.061, +0.032], p 0.59) | −0.023 | −0.023 | −0.110, +0.061, 0.000, 0.000, +0.014 | +0.025 / +0.025 | −0.023 / −0.050 | −0.022 (147) | fail |
| x22b_cnn_hn_jet | 0.877 (+0.020 [−0.032, +0.050], p 0.59) | +0.023 | +0.020 | +0.068, +0.024, −0.016, −0.018, +0.029 | 0.000 / 0.000 | +0.032 / +0.036 | +0.028 (156) | pass |
| x22c_cnn_hn_all | 0.898 (+0.041 [−0.003, +0.077], p 0.07) | +0.044 | +0.041 | +0.027, +0.012, +0.048, +0.036, +0.087 | +0.025 / +0.025 | +0.050 / +0.054 | +0.044 (159) | pass |

- Mined hard negatives per fold: x22b (jet pool) ACRAS1-8 full quota (1,434-1,709 of 7,932-11,803 candidates), ACRAS2-8 1,486-1,831 of quotas 3,838-5,488 (2,981-3,604 candidates); x22c (all pool) full quota at both stations (91,113-120,593 candidates) [kuma logs 17_research_x22b/x22c].
- False alarms per 24 h on val (jet overlap / untracked / no aircraft): x0_cnn 8.10 / 0.43 / 2.46; x22b 7.89 / 0.27 / 2.77; x22c 8.02 / 0.35 / 2.44 [pair_fa_kinds_*_val.csv].
- x22e_cnn_combo not run: only the two hard-negative arms could pass, and R55 gives x22e the better one's flags [R56].
- Registered by the min rule: x22c_cnn_hn_all (+0.041 against +0.020) [R56], [kuma logs acras-wfinal-5250846.out].

W-final (test folds, once; 2,483 core passes; reference x0_cnn 2,117 / 2,483 = 0.853) [R57]:

| | x22c_cnn_hn_all |
|---|---|
| recall_core | 0.855 (+0.002, CI [−0.022, +0.028], p 0.72) |
| Causal | 0.845 (+0.005, [−0.020, +0.028], p 0.63) |
| Per fold core / causal | 0.000, −0.048, +0.017, −0.004, +0.053 (3 of 5 ≥ 0) / 0.000, −0.042, +0.019, 0.000, +0.056 (4 of 5) |
| Test FA/h all hours (x0_cnn 0.938 [0.900, 0.978]) | 0.919 |
| Test FA/h daytime (x0_cnn 1.063 [1.018, 1.110]) | 1.048 |
| ACRAS1-8 / ACRAS2-8 core | +0.024 / −0.010 (causal +0.030 / −0.009) |
| Airport path (1,251 passes) | −0.020 |
| False alarms per 24 h, jet / untracked / no aircraft | 9.49 / 0.37 / 1.71 → 8.96 / 0.30 / 1.87 |
| Conditions | 1 fail, 2 fail, 3 fail, 4 fail (core), 5 pass, 6 pass; airport guard pass |
| Outcome | fails; R54 CNN stays (models/final 0.9642); `models/final_cnn_hn_all` (0.9830) on Kuma not promoted |
| Val gain that did not hold | +0.041 on 342 passes |

### 4.13 Task 20: held-out days (laptop, 10 Dec 13:53-14:01, once)

Run on the main clone at a9ccc24 with the R54 bundles (`models/final_cnn` threshold 0.9642, `models/final_baseline` 0.9587), passes from R54 part 1, delay −1.0 / −1.0 s; `evaluate-days --model cnn` 247 s, `--model baseline` 205 s, `review-list` 2 s, `figures` 1 s [artifacts/tables/task20/task20_run.log], [R57]. Eval days 2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21; robustness days 2026-07-29, 2026-08-01 (ACRAS2-8 fault), both stations, 191.4 scored hours on eval days. FA/h counts false-alarm and wrong-type events (untracked events apart).

| Eval days, at the validation threshold | CNN | HGB baseline |
|---|---|---|
| recall_core, all hours | 0.808 (59 / 73) | 0.507 (37 / 73) |
| recall_core, day / night | 0.800 [0.687, 0.879] (52 / 65) / 0.875 (7 / 8) | 0.538 (35 / 65) / 0.250 (2 / 8) |
| FA/h, all hours | 0.60 | 0.51 |
| FA/h, day / night | 0.869 [0.722, 1.046] / 0.047 | 0.564 / 0.408 |
| Events day: false alarm / wrong type / untracked | 9 / 102 / 2 | 4 / 68 / 4 |
| Events night: false alarm / wrong type / untracked | 3 / 0 / 0 | 25 / 1 / 14 |
| Recall at ≤ 1 FA/h read off the held-out curve | 0.822 (60 / 73) at 0.663 FA/h, threshold 0.949 | 0.425 (31 / 73) at 0.313 FA/h (curve grid) |

| Station, season (eval days) | Core passes | CNN recall_core | CNN FA/h | HGB recall_core | HGB FA/h |
|---|---|---|---|---|---|
| ACRAS1-8 summer | 7 | 0.857 [0.487, 0.974] | 0.335 | 0.714 | 0.272 |
| ACRAS1-8 winter | 11 | 1.000 [0.741, 1.000] | 0.460 | 0.909 | 0.398 |
| ACRAS2-8 summer | 30 | 0.700 [0.521, 0.833] | 0.563 | 0.267 | 0.876 |
| ACRAS2-8 winter | 25 | 0.840 [0.653, 0.936] | 1.022 | 0.560 | 0.501 |

- CNN per station-day (core hit / passes, FA events): 2025-07-02 ACRAS1-8 5/5 (1), ACRAS2-8 11/19 (4); 2025-07-19 1/2 (1), 10/11 (3); 2025-12-16 4/4 (0), 14/16 (2); 2026-02-21 7/7 (0), 7/9 (1) [eval_cnn.csv].
- Robustness days (CNN): recall_core 23 / 28 (day 22 / 27, night 1 / 1); FA/h day 2.17, night 0.65; ACRAS2-8 2.40 FA/h (FA events 9 and 14 on 29 Jul and 1 Aug) against ACRAS1-8 0.93. HGB 19 / 28, ACRAS2-8 2.04 FA/h.
- Distance bands, all passes (CNN / HGB): 0-3 km 0.772 (44 / 57) / 0.439; 3-5 km 0.286 (16 / 56) / 0.214; 5-10 km 0.208 (20 / 96) / 0.188.
- Engine (core passes, CNN / HGB): turboprop 0.812 (56 / 69) / 0.507; piston 0.750 (3 / 4) / 0.500.
- Review list: 14 unmatched CNN events on the eval days (the 12 false alarms and 2 untracked; fewer than the 50 asked) in `results/manual_check.csv` (local, carries times).
- Flight-data check of those 14 (`scripts/analysis/fa_aircraft.py heldout`, the §6.2 method: any tracked aircraft of any class within 15 km agreeing with the sound direction on at least half the seconds): 1 matches an aircraft of UNKNOWN class (1.6 km, 18° elevation, 53 % of seconds); 6 have aircraft within 15 km but none in the sound direction (median nearest 10.8 km); 7 have no aircraft within 15 km. Chance-level match rate 0.03. Median sound elevation 25° (none below 10°). By station and period: ACRAS1-8 day 2; ACRAS2-8 day 9, night 3 (all 3 night events without any aircraft within 15 km). By day: 2025-07-02 6, 07-19 4, 12-16 3, 2026-02-21 1 [results/fa_analysis/fa_aircraft_heldout_tol10.csv, local].
- Spectrogram pack for the user's visual check: `results/review/heldout_cnn/index.html` (the 14 events and 4 real propeller hits for comparison; local, not opened by the agent); verdicts not yet given.
- Figures: `report/figures/detection_curve.png` (detection rate against false alarms per day, both models, validation-threshold points marked), `report/figures/recall_by_band.png`.
- Reference: CV test folds 0.869 [0.855, 0.881] at 0.907 FA/h (§4.1); the held-out 0.808 has Wilson interval about [0.70, 0.88].

### 4.14 Detection curves of every model (R58; 10 Dec)

`python -m acras.research.curves --runs ... --split val` and `--split test --unseal` (R51 first-exceed rule), drawn for the report by `scripts/analysis/plot_curves.py` into `report/figures/curves_26w.png` and `curves_r54.png` (validation left, test right). 26 weeks: laptop, code 240706f (the 26-week caches need the 26-week fold layout; at the current code the truth check stops with "480 truth passes got no extras"), val 4 min, test 79 min; the HGB, CNN and x20b rows reproduce the 8 Dec curves exactly. 29 weeks: Kuma job 5264882, code 40503be, val 807 s, test 4,609 s [artifacts/tables/laptop/research/curves_26w], [artifacts/tables/kuma_r54/research/curves_r54], [R58].

Recall % at 1 / 2 / 5 / 10 / 20 / 50 / 100 false alarms per 24 h; operating point (R45 thresholds): recall % at FA per 24 h.

| Data, split | Model | Curve | Operating point |
|---|---|---|---|
| 26 w, test (2,326) | HGB | 24.9 / 33.8 / 47.7 / 56.7 / 66.3 / 77.1 / 84.7 | 71.5 at 25.2 |
| | CNN | 23.8 / 31.5 / 51.4 / 69.8 / 78.8 / 90.1 / 95.1 | 84.7 at 20.6 |
| | x20_crnn | 28.7 / 39.1 / 53.3 / 64.2 / 73.3 / 86.4 / 93.5 | 81.0 at 23.4 |
| | x20b_crnn | 29.5 / 42.0 / 57.0 / 71.1 / 79.7 / 89.6 / 94.5 | 85.4 at 23.3 |
| | x20c_crnn | 31.6 / 39.3 / 59.2 / 69.3 / 79.2 / 88.2 / 95.2 | 84.6 at 22.7 |
| 29 w, val (342) | HGB | 24.0 / 34.5 / 52.0 / 62.0 / 72.8 / 82.5 / 87.7 | 75.7 at 21.3 |
| | CNN | 33.9 / 44.4 / 61.7 / 74.6 / 84.8 / 92.4 / 95.6 | 85.7 at 18.1 |
| | x22a | 33.3 / 39.8 / 61.1 / 69.9 / 81.6 / 89.8 / 95.0 | 83.9 at 18.1 |
| | x22b | 30.7 / 40.6 / 61.1 / 72.5 / 83.0 / 92.7 / 95.3 | 87.7 at 18.1 |
| | x22c | 31.9 / 41.8 / 66.4 / 77.5 / 87.7 / 94.4 / 96.2 | 89.8 at 18.1 |
| | x22d | 32.7 / 40.9 / 57.9 / 73.1 / 83.9 / 89.8 / 94.2 | 85.1 at 18.2 |
| 29 w, test (2,483) | HGB | 23.9 / 35.0 / 49.1 / 57.8 / 66.6 / 76.7 / 83.6 | 73.2 at 25.3 |
| | CNN | 29.8 / 38.8 / 56.9 / 71.2 / 81.4 / 89.6 / 94.8 | 85.3 at 22.5 |
| | x22a | 25.1 / 32.6 / 49.2 / 62.2 / 77.1 / 88.9 / 93.9 | 82.9 at 21.7 |
| | x22b | 26.9 / 35.1 / 52.5 / 66.0 / 79.1 / 88.7 / 94.4 | 84.1 at 20.9 |
| | x22c | 29.1 / 38.0 / 57.9 / 72.0 / 81.5 / 91.1 / 94.8 | 85.5 at 22.0 |
| | x22d | 23.6 / 32.1 / 48.5 / 65.2 / 79.3 / 88.7 / 93.6 | 82.4 at 21.5 |

- 26-week val curves as §4.9 for HGB, CNN, x20b; x20 and x20c val in `curves_26w/det_val.csv`.
- Newly unsealed test readouts (descriptive only, R58): x20_crnn 81.0 %, x20c_crnn 84.6 %, x22a 82.9 %, x22b 84.1 %, x22d 82.4 % at their operating points, all at or below their CNN reference.

### 4.11 Planned runs not done

| Run | Status | Source |
|---|---|---|
| Energy-only CV (`acras cv --model energy`) | not run (no table, no ledger entry) | [plan T20 step 5], [res/] |
| X6 (M2 tonal/VLF HGB, M3 4-class HGB) | not run (no table, no ledger entry) | [rp §4] |
| X7, X8, X10-X18 | not run; stage 3 rebuilds dropped before the cutoff | [rp §8] |
| X9 / X9c / X10 | skipped by user ruling "skip X9/X10" (G1 "null expected"; short list closed and read; other teams build JET/HELI); typed-head code stays untested on real data; no HELI download | [R49] |
| X19 (3-seed re-run of a winner) | not run (no winner) | [R47] |
| Per-station threshold as an arm | not an arm (val readout only, §6.4) | [hn-spec §1] |
| x22b_cnn_hn_jet test readout | not a W-final (not the registered arm); its test curve opened for description only (§4.14) | [R56], [R58] |
| x22e_cnn_combo | not run (duplicate of a hard-negative arm) | [R56] |

---

## 5. Failures and changes made because of them

| # | Date | What failed | Evidence | Change | Source |
|---|---|---|---|---|---|
| 1 | 1 Dec | 24-complete-hour gate unreachable | ACRAS1-8 never 24 complete hours on 27 days; 2-5 dropouts of 2-6 min/day | coverage ≥ 99 % rule | [R33] |
| 2 | 1 Dec | Summer eval days faulty | ACRAS2-8 Tannay fault on 2026-07-29, 08-01 | moved to robustness days; new summer eval days in 2025 | [R34] |
| 3 | 1 Dec | Too few PROP windows | 10 weeks → 1,174 PROP windows (target 3,000) | +16 weeks | [R35] |
| 4 | 1 Dec | First added June 2025 weeks empty | no flights before 2025-06-15 20:00 UTC | 2025-06-02, 06-09 → 2026-08-03, 08-10 | [git 9d7408f], [R35] |
| 5 | 2 Dec | 13 folds too thin | test groups 88-597 PROP windows, 2-4 val station-days | 5 groups round-robin | [R38] |
| 6 | 2 Dec | Absolute bearing leaked | argmax of a quiet second = bin 0 (north); tied bins made azimuth features change under rotation in a third to a half of real windows | tie-aware peak, rotation anchored on first peaked second, NaN features without peak; checked on 31,445 windows | [R36], [git 805ceb7, 78fa7b7, 336d848] |
| 7 | 2 Dec | HGB crash on an all-NaN feature column | probe "window shape cannot be larger than input array shape" | baseline tolerates all-NaN columns | [L Task 18], [git bb6ace9] |
| 8 | 2 Dec | CV test slots crossing midnight could overlap the val group / score dropped days | review I1 (0 of 7,756 real slots cross midnight: guard, not a live leak) | slot kept only if every day it touches is a selected test-group day; one held-out guard incl. robustness days and lead-in | [R41], [git e6d9a7f], [L ⚠️ items] |
| 9 | 2 Dec | CV not resumable; flag runs would overwrite headline tables | final review I1, I2 | per-fold tables merged, `--folds`, flag suffixes, pooled row, NaN-fold refusal | [R40], [R42], [git 6c4bfe2] |
| 10 | 2 Dec | 3 km training core too small vs IAV guidance | IAV transcript (5 km) | 5 km core PROP/JET, 3 km HELI; all labels/windows/CV regenerated | [R43] |
| 11 | 2 Dec | Audibility check pinned to 3 km | 773 PROP passes at 3-5 km (≥ 15°) labelled without audibility check | audibility over 5 km core (c693a3c) | [L R43 C1] |
| 12 | 2 Dec | Distance-dependent audibility window | chance-audible 44-56 % on mute close passes (c693a3c); review: 9-20 % (60 m/s) / 48-68 % (40 m/s) at 3.0-3.7 km; fixed background bearing passed every 3-5 km mute pass | fixed 90 s CPA window, noise-map seconds left out; chance 1-4 %; calibrate runs twice | [L R43 review], [R43], [git 034b97e] |
| 13 | 3 Dec | Coarse threshold grid | ~37 % (CNN) / 26 % (HGB) of val FA budget unused, ~0.05 recall | refined search (R45); all CV, bundles regenerated (R46) | [R45], [L 2026-12-03] |
| 14 | 3 Dec | Refined value between float32 levels could breach the cap | fuzz: 208 of 300 adjacent-level cases | float32 snapping, Python-float comparison | [L 2026-12-03], [git 4989e87] |
| 15 | 3 Dec | Research plan review | 1 critical (overlap mixing on hum-relative dB gives NaN/−inf), 10 important (null design, chance hits, selection on test folds, single-label targets, …) | rp §11 changelog; mixing moved to raw power | [rp §11], [L 2026-12-03] |
| 16 | 3 Dec | Research runner review round 2 | test readout not sealed; per-fold SHA aborts; sampler confound; off-centre causal window | sealing, x9c control, overlap causal hit | [L 2026-12-03], [git 5c58df9, 13cad19, a61efaf] |
| 17 | 3 Dec | Stage-0 tools review | X4/X5 test readouts unsealed; X4 picked on readout split; hysteresis/min-duration read the future; 200-quantile grid quantised ceilings; null conditioning; FA rate by rows; 19 surviving mutants | fixes a0a4f4f, e11b72c, d90ef2d, 5a51699 | [L 2026-12-03] |
| 18 | 3 Dec | Truth extras bugs | 1 of 30,331 passes over midnight kept wrongly; 1,795 test truth passes of one fold without extras | 85d36a8, f3013a6; flight chaining 60 → 120 s (609f039) | [git] |
| 19 | 3 Dec | Noise bar from 3 test seeds at coarse thresholds (S = 0.039) | plan wants 5 seeds on val | 5 val seeds: S = 0.013 | [L 2026-12-03, 2026-12-04] |
| 20 | 4 Dec | X5 averaging | val +0.035 → test +0.009 (p 0.44), FA/h above bound | not adopted; CNN stays | [R48] |
| 21 | 7 Dec | Curve pick rule | FA non-monotone in threshold under event merging; old rule could pick a near-median threshold at 200-1000 FA/day | first-exceed pick | [R51], [git c0aa2df] |
| 22 | 7 Dec | Calibration in `score_sound` could change events | float32 ties of calibrated score and threshold | calibration in `predict` only | [R51] |
| 23 | 8 Dec | CRNN x20b | val +0.031 → test +0.006 (p 0.73), FA/h above bound | not adopted | [R53] |
| 24 | 8 Dec | R54 May val day | 2026-05-27 failed at both stations; Saturday 05-30 also failed at both | accepted (R35 precedent) | [L 2026-12-08] |
| 25 | 8 Dec | Per-station threshold | CNN val recall 0.858 → 0.833 | not an arm | [hn-spec §1] |
| 26 | 8 Dec | x22d registered as a no-op | CNN ignored `x.nd` | nd fed as a direction channel (8669f51); then values 1e-4 to 1e-3 left it near a no-op → channel x 8100 (f1b6319) | [R55a], [git] |
| 27 | 8 Dec | Spurious elevation velocity | argmax of an all-zero second reads bin 0 | elevation velocity 0 where a second has no elevation mass | [R55a (d)], [git ba10896] |
| 28 | 8 Dec | Kuma job 5234382 | no `uv` on compute nodes | binaries from `~/acras/repo/.venv/bin` | [L 2026-12-08] |
| 29 | 8 Dec | Kuma stage 1 6 h limit | step 4 would end ~18:10 after the 17:52 limit | 5234486 cancelled 16 min into step 4; 5234935 (12 h) resumed at step 4 | [L 2026-12-08 15:36] |
| 30 | 8 Dec | Kuma CUDA mismatch | torch 2.15.0+cu132 needs a newer driver than the nodes' CUDA 12.6: `cuda False` | Kuma venv torch 2.14.1+cu126 (checked on an L40S); laptop and uv.lock stay 2.15.0; stage scripts exit without CUDA | [L 2026-12-08 19:10] |
| 31 | 9 Dec | Kuma home quota | stage 3 job 5245390 stopped in x22c fold 4: `OSError: [Errno 122] Disk quota exceeded` (100 GB: data 31 GB, caches 68 GB) | pip cache (20 GB) deleted; fold 4 rerun alone (job 5250845), folds 0-3 kept | [R56a] |
| 32 | 10 Dec | x22c_cnn_hn_all | val +0.041 → test +0.002 (p 0.72) | not adopted; R54 CNN stays | [R57] |

Code fixes before the first real run (2 Dec, Tasks 14-17 reviews): baseline val loss class-weighted (ae8f219); atomic bundle save (fd25d88); select-final refuses a partial CV table (3b89097); bundle save/load hardening (bb6ace9, 7078bf4, 3dfdb0a) [git].
Label/dataset fixes 26-27 Nov: OTHER blocked near untyped aircraft (3d4e8ee, R26) and near other-class aircraft (4b94382); delay fallback without evidence (1f34177); negative windows per station-week (ec67d2c, R31) then quotas decoupled from jet windows (9a5be28, R32) [git].

---

## 6. False-alarm investigation (8 Dec)

All on continuous val days (1,069 h), pre-R54 caches, CNN at the R45 threshold unless stated [hn-spec §1], [L 2026-12-08].

### 6.1 Profile (`fa/fa_profile.py`)

| Model | FA events | Per 24 h | Breakdown | Source |
|---|---|---|---|---|
| CNN | 473 | 10.6 | 76 % overlap a JET/HELI arrival window (chance level by seconds 60 %; X1 hour-matched null ~0.88 of rows), 21 % no tracked aircraft, 3 % untracked; ACRAS2-8 63 %; nearest jet ≤ 3 km 60 %; ≥ 2 jets 55 %; median length 11 s; median peak score 0.996 | [L 2026-12-08], [hn-spec §1] |
| CRNN (x20b) | 545 | not recorded | +57 no-aircraft, +14 untracked vs CNN; early morning 02-05 UTC | [L 2026-12-08] |
| HGB | 709 | not recorded | 265 no-aircraft; night 22-03 UTC; ACRAS2-8 | [L 2026-12-08] |

Counting base differs from X1 (§4.6): X1 counts daytime FA rows and events; the profile counts all-hours events.

### 6.2 Flight-data attribution (`fa/fa_aircraft.py`, CNN, 473 events)

Rule: every tracked aircraft of any class within 15 km put in apparent geometry; it explains an alarm when it agrees with the measured sound direction on ≥ half the alarm's seconds; chance by shifting aircraft geometry 10-60 min (20 draws) [hn-spec §1].

| Verdict | Jet/heli in truth | No aircraft in truth | Untracked | All |
|---|---|---|---|---|
| Sound points at a tracked JET or HELI | 119 | 2 | 0 | 121 (26 %) |
| Points at an aircraft the truth leaves out (PROP 10-15 km, UNKNOWN, ground) | 10 | 5 | 1 | 16 (3 %) |
| Aircraft within 15 km, none in the sound's direction | 229 | 45 | 6 | 280 (59 %) |
| No tracked aircraft within 15 km | 2 | 49 | 5 | 56 (12 %) |
| Total | 360 | 101 | 12 | 473 |

- Matched vs chance: 36 % vs 4 % (jet/heli in truth), 7 % vs 2 % (no aircraft), 8 % vs 0.4 % (untracked); jets matched: 100 of 113 at ACRAS2-8 [hn-spec §1], [L 2026-12-08].
- Of the 16 "left out": PROP 10-15 km 5, UNKNOWN 10, ground 1 [L 2026-12-08].
- Unexplained (336, 71 %): median sound elevation 28°; 11 % below 10° (6 % at ACRAS1-8, 15 % at ACRAS2-8) [hn-spec §1].
- 20° tolerance: JET/HELI matches 121 → 129 (+4 on ground), chance 4 % → 9 % [L 2026-12-08], [hn-spec §1].
- Replaces the earlier arrival-window time-shift estimate (12.5 % jet share), which could not see direction [hn-spec §1].

### 6.3 Airport axis (`fa/fa_axis.py`; absolute bearings for analysis only)

- ACRAS2-8: 88 of 100 jet-matched FAs from 30-150°; 128 of its 198 other FAs from 30-120° (the hn-spec's "30-150°" for these 128 is a misstatement: the per-sector counts 31 + 49 + 48 = 128 are the 30°, 60° and 90° sectors); ACRAS1-8: 22 jets, no dominant direction [hn-spec §1], [L 2026-12-08].
- ACRAS2-8 val core PROP passes: 169 of 208 (81 %) in the same sector; CNN val recall 0.834 there, 0.795 outside [hn-spec §1].
- User concern (jets always on the same airport axis → hard negatives could overfit it); safeguards proposed A (cross-station check) / B (sector cap); chosen: airport-path guard on ACRAS2-8 propeller recall (6ed1523) [L 2026-12-08], [hn-spec §1, §7].

### 6.4 Options 1 and 3 (user: "do options 1, 2, 3, 5")

- Option 1, review pack: 56 images (30 no-aircraft, 10 untracked, 10 jet-overlap FAs, 6 real propeller passes), `results/review/fa_val_x0_cnn/`, git-ignored, not opened by the agent; the user did not grade them and asked instead to use the flight data to determine their nature ("use the aircraft data to determine their nature", 8 Dec), which gave §6.2 [hn-spec §1], [L 2026-12-08].
- Option 3, per-station threshold (R45 rule on each station's own val days): CNN pooled val recall_core 0.858 → 0.833 (ACRAS1-8 0.918 → 0.927, ACRAS2-8 0.827 → 0.784); HGB 0.764 → 0.761; CRNN 0.890 → 0.896. ACRAS2-8 spends 1.11 daytime FA/h under the pooled rule and holds two thirds of the core passes [hn-spec §1].
- Option 2 → arm x22d_cnn_nd; option 5 → hard-negative arms (§7) [L 2026-12-08].

---

## 7. Implemented but not yet run

| Item | What exists | Commit / ruling |
|---|---|---|
| Hard-negative mining | `models/hardneg.py`: round-1 model scores the training groups' whole val days; candidates = valid 20 s windows of NONE/OTHER labels without sweep flag, not sharing a second with a stored training window; per-station quota `hard_neg_ratio` 1.0 x PROP training windows (before reversal), highest score first, ≥ 20 s apart; pools `jet` (sound direction agrees with a tracked JET/HELI on ≥ half the seconds) and `all`; round 2 = fresh model, same seed; mined windows also time-reversed | 3b017a7, f3c34dd, 9f773a8; [R55], [hn-spec §5] |
| Motion channels (CNN) | azimuth-peak velocity (wrapped), elevation-peak velocity, azimuth-peak flag; 225 → 228 direction channels | 975ae53, ba10896; [R55a (d)] |
| Noise-density channel | `x.nd` as one more channel (226; 229 with motion), x 8100; CRNN refuses the flag | 8669f51, f1b6319; [R55a (a)] |
| Registered arms | x22a_cnn_mo, x22b_cnn_hn_jet, x22c_cnn_hn_all, x22d_cnn_nd vs the R54 x0_cnn; x22e_cnn_combo if ≥ 2 arms pass (added by a one-entry commit) | 0734cd2; [R55], [R55a (c)] |
| Screen and guards | W-screen + airport-path guard (ACRAS2-8 core passes with CPA bearing 30-150°, not down > 0.03; missing slice fails); `airport_path` and `fa_kinds` tables reported, not gated; arm cache flag check | b5b2c55, f3a9794; [R55] |
| Promotion path | `train-final --exp`, `select-final --exp ARM --force cnn --reason R5x --promote`, `calibrate-bundle`; Task 20 commands with `--exp` | 0734cd2, ad63139; [R55], [R55a (b)] |
| Stage 3 job | `stage3.sbatch`: x22a, x22d, x22b, x22c (5 folds each), each followed by `stage0 --pair … --split val`; run 9 Dec (§4.12) | [kuma/stage3.sbatch], [R56a] |
| Deadlines | if no arm wins or W-final is not read by 12 Dec evening, the R54 CNN stays; Task 20 on 13-17 Dec | [R55] |
| Task 20 code | `evaluate-days`, held-out curve (with FA/day), `review-list`, `figures`; supervisors' graph on eval days; day/night partition; refuses rerun without `--force`; 632 tests at merge | 597fbc2, 4bf1b7e, e922293; [L 2026-12-08] |
| Typed-head research code | `x9_cnn3`, `x9c_cnn3_prop_only`, 4-class HGB; untested on real data | [R49] |
| Report limit stated in R55 | one station near an airport: transfer to another airport's geometry cannot be tested | [R55] |

Test suite size at merges: 313 (Task 18) → 357 → 384 (R43) → 434 (research harness) → 487 (R45) → 577 (stage 0) → 616 (CRNN) → 632 (Task 20) → 697 (hard negatives) [L].

---

## 8. Infrastructure

### 8.1 Machines

| Machine | Use | Facts | Source |
|---|---|---|---|
| Laptop (main) | downloads (API key never leaves it), all runs to 8 Dec morning | 8 GB RAM, ~28 GB free disk; PyTorch MPS; torch 2.15.0 | [spec 3.1], [L 2026-12-08 19:10] |
| SCITAS Kuma | R54 rebuild (stages 1-2), stage 3 (x22 arms) and W-final | allowed by R50 (user: "these rules are changed"); account cs-433, partition l40s, 1 GPU, ≤ 8 cores/GPU, ≤ 5,900 MB/core (46G), data in private `~/acras` (700), never `/work/cs-433`; uv env Python 3.12.14 | [R50], [L 2026-12-08], [kuma/stage*.sbatch] |

### 8.2 Kuma jobs

| Job | Content | Outcome | Source |
|---|---|---|---|
| 5234382 | stage 1 | FAILED: no `uv` on compute nodes | [L 2026-12-08] |
| 5234486 | stage 1 (6 h) | 01_calibrate 10,063 s, 02_label 2,041 s (343 station-days), 03_noise_maps 319 s; cancelled 16 min into step 4 (6 h limit) | [L 2026-12-08 15:36] |
| 5234935 | stage 1b (12 h), steps 4-5 + snapshot | COMPLETED 18:55 | [L 2026-12-08 19:00], [kuma/stage1b.sbatch] |
| 5239561 | stage 2 (24 h limit) | COMPLETED 01:56 on 9 Dec, 6 h 56 min; CNN bundles record torch 2.14.1+cu126 | [L 2026-12-09] |
| 5245390 | stage 3 (36 h limit), x22a, x22d, x22b, x22c | started 10:31 on 9 Dec; x22a 5,392 s + screen 495 s, x22d 5,150 + 494 s, x22b 12,194 + 539 s; FAILED 20:18 in x22c fold 4 (disk quota) | [R56a] |
| 5250298 | stage 4 (afterok 5245390) | never started (dependency never satisfied), cancelled | [R56a] |
| 5250845 | stage 3c: x22c fold 4 + screen | COMPLETED 20:41-21:28 (2,308 + 488 s) | [R56a] |
| 5250846 | stage 4: arm choice, test readout, train-final | COMPLETED 21:28-22:32 (readout 1,573 s, train-final 2,279 s) | [R57] |

- Data copy: rsync dropped at 4.5 GB (ssh closed, rc 255), resumed with keepalives and 5 retries; complete ~12:20 on 8 Dec (14,479 files, apparent sizes identical); `acras.duckdb*` excluded [L 2026-12-08].
- Code: rsync from the main clone at e922293 (excludes .env, .claude, .venv, data, results, models, logs); updated to 40503be by git bundle (deps unchanged) [L 2026-12-08].
- Kuma unreachable off campus without VPN; openrsync drops nanosecond mtimes (data fingerprint uses mtimes) [L "2026-12-08" 23:54].
- Delay fit on Kuma: about 3 h per pass over ACRAS2-8's 35,953 passes [kuma/stage1b.sbatch comment].

### 8.3 Laptop compute times

| Job | Time | Source |
|---|---|---|
| CV HGB, 3 km | 1,902 s wall, peak RSS 3.5 GB; threshold scan 1-1.7 min/fold | [L Real CV baseline] |
| CV CNN, 3 km | 2,200 s, 2.8 GB | [L 2026-12-02] |
| R43 rerun | 2 Dec 19:12 → 3 Dec 05:06; 01_calibrate 52 min; 04_calibrate 4 h 38 min (CPU contention with the research workflow suspected); 05_label 17 min; build-dataset 21 min; CV HGB 31 min | [L 2026-12-02/03] |
| X0 (HGB + CNN) | 78 min (09:18-10:36) | [L 2026-12-03] |
| R45 rerun | done 17:03 (laptop slept ~13:00-14:06) | [L 2026-12-03] |
| Stage 0 official | X1 alone 2 h 26 min; laptop slept 25 times 18:00-22:59 | [L 2026-12-03] |
| CRNN variants | x20 47 min (607 + 2,205 s), x20b 52 min, x20c 71 min; pre-run estimate 70 / 75 / 115 min | [L 2026-12-08] |
| R54 part 1 | 09:21-09:50: flights 165-190 s per week, meteo 4-5 s, passes 74 s, slots 2 s, sound 870 s, eval 212 s | [kuma/part1.out] |
| Test suite | 20 s → 55-59 s after Task 18; `test_cv` 40 s idle (target ~20 s, accepted) | [L Task 18] |

### 8.4 Tooling and workflow failures

- GitHub pushes failed on github.com:443 timeouts (2 Dec; R43 merged by a retry loop at attempt 3, 20:19) and several times because the active gh account was CI-only (3-8 Dec) [L].
- Agent workflows: first CRNN integration aborted because the Bash 2 min default timeout was shorter than the test suite; T2/T5 builds and final review died on network `ENOTFOUND`; second workflow: all 6 agents died on `ENOTFOUND`; third (4 attempts per agent) completed 9/9 [L "2026-12-08" entries].
- Research fix agent could not write in its worktree (subagents inherit the session's pin) → patches applied by the coordinator [L 2026-12-03].
- Supervisor rule: report is the students' own work; code produces tables and figures only, never report prose; no `report/main.tex` written by agents [crnn-plan Global Constraints], [L 2026-12-08].

---

## 9. Open items

| Item | State | Source |
|---|---|---|
| Stage 3 (x22 arms), W-screen, registration, W-final | done: x22c registered, fails W-final; R54 CNN stays | [R56], [R57] |
| Task 20 real run (evaluate-days, review-list, figures) | done 10 Dec on the R54 bundles (§4.13); flight-data check of the 14 review-list events done; visual check in `results/review/heldout_cnn/` waits for the user | [R57] |
| R54 Kuma bundles and caches back on the laptop | models/final* and all result CSVs copied (9 Dec, `results/kuma_r54/`); data/interim and data/processed not copied | [L 2026-12-08 ~10:50], [kuma/s2] |
| R54 addendum for the failing Saturday val day 2026-05-30 | written as R54a (14 Dec) | [R54a] |
| `report/data_summary.md` | updated 10 Dec to the 29-week (R54) state | [DS] |
| Transfer checks | R54 rerun done 14 Dec with the current threshold rule (§4.3) | §4.3 |
| Noise bar S on R54 data | done 14 Dec: S = 0.018 on val, test SD 0.006 (§4.5) | [R47] |
| Parked code item | per-fold CSV write not atomic: closed without a fix (user, 14 Dec): no further `acras cv` run is planned, and a truncated fold row reads NaN and is refused by select-final | [L Task 18 residuals] |
| Deferred research code | `other_cls` label column; `target=` parameter in evaluate.py | [rp §9] |

### Conflicts between sources

| Topic | Source A | Source B | Newer / note |
|---|---|---|---|
| Station distance | 3.7 km [rp §7] | 3.8 km [plan T18] | rp (2026-12-02/03) is newer |
| Ledger dates for CRNN build and x20 start | "2026-12-08" [L lines on wf_60ede644, wf_924494b5, wf_b38d5a33, "23:54"] | git timestamps 2026-12-07 18:14-21:01; x20 done 02:44 and R52 at 02:52 on 8 Dec | git timestamps; the ledger entries describe 7 Dec evening |
| R43 HGB pooled FA/h upper bound | 0.78 [L 2026-12-03 02:07] | 0.7746 → 0.77 [res/coarse_threshold/cv_baseline.csv] | rounding; table value used |
| Wrong-type share of 3 km CNN false alarms | 86 % [L research workflow] | 1,044 / 1,218 = 85.7 % [rp §2], [res/r3km_core/cv_cnn.csv] | same quantity, rounded |
| CV FA events on val (CNN) | 377 FA events, 689 rows (daytime) [X1] | 473 FA events (all hours) [FA profile] | different bases, both recorded |
| Excess wrong_type over null | smoke: CNN +0.011, HGB +0.025 [L 2026-12-03] | official: CNN +0.018, HGB +0.008 [res/research/stage0/x1_attribution_*_val.csv] | official (after review fixes) is newer |
| ACRAS2-8 non-jet false alarms by bearing | "unexplained ACRAS2-8 FAs 128/198 from 30-120 deg" [L 2026-12-08 axis check] | "128 of its 198 other false alarms come from one side (30-150 deg)" [hn-spec §1] | ledger is right: the 128 fall in the 30°, 60° and 90° sectors (30-120°); the hn-spec sentence is a misstatement (88/100 jet-matched FAs are the ones from 30-150°) |
| Unsure share expectation | runbook expects higher unsure share at ACRAS2-8 [rb §5] | measured higher at ACRAS1-8 (40.8 % vs 30.4 %) [DS] | measurement; [DS] explains it by station geometry |
