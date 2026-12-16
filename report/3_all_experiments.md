# All the experiments: the record of the project

Everything that was built, trained, measured and decided in this project, with its numbers. It is the master list of facts for the
report. Aggregate numbers only. The best of it is on one page, [`1_best_results.md`](1_best_results.md). The choices and their reasons are in the
[rulings](5_decisions.md) (R1 to R92), the data in
[`4_data_and_preprocessing.md`](4_data_and_preprocessing.md), what worked, what did not and what is left in [`2_what_worked_what_failed.md`](2_what_worked_what_failed.md), the words in the
[Terms](../README.md#terms) of the root README.

The project went through **two approaches to the same task**. The first one (package `acras_v1`) reached a ceiling that three attempts could not
pass. The second one (package `acras_v2`) started again from the raw data after the first of these three attempts had failed, while the two others were carried through. It has
other labels, other inputs and other training examples, and led to the final model. In the names of files and folders, the first approach is `v1` and the second `v2`. The steps are given in their order, without dates; the dates of the work are in the git history.

**Contents**

- [0. The project in steps](#0-the-project-in-steps): the whole story on one page, and one table on the same days
- **Part 1, first approach:** sections 1 to 9 ([timeline](#1-timeline), [data](#2-data-and-preprocessing), [evaluation](#3-evaluation-protocol),
  [runs](#4-training-runs-and-readouts), [failures](#5-failures-and-changes-made-because-of-them), [false alarms](#6-false-alarm-investigation),
  [What was built for the last trainings of v1](#7-what-was-built-for-the-last-trainings-of-v1), [infrastructure](#8-infrastructure), [open items](#9-open-items))
- **From one approach to the other:** [section 10](#10-the-two-approaches-side-by-side), their rules, the common rule, the same days
- **Part 2, second approach:** [list of the experiments](#11-second-approach-all-the-experiments), then entries 1 to 53 in four rounds, and entry 54, the test days

**How it is cited:** "§4.13" is a section of part 1 or of the comparison, "entry 26" or "experiment 26" an experiment of the second approach.

## 0. The project in steps

### 0.1 What was done, in order

| Step | What was done | Main result | Where |
|---|---|---|---|
| **First approach** | | | |
| 1. Data and labels | 10, then 26, then 29 study weeks of sound around flight passes; four labels per second from the flight tracks; quality gate, sound delay, audibility check, background removed | 79,944 training windows of 20 s, 9,993 of them propeller | §2 |
| 2. Baseline and first CNN | boosted trees on 20 features, then a CNN with a spectrum branch and a direction branch | share of core passes found: 0.715 (trees) and 0.847 (CNN) at about 1 false alarm per hour | §4.1 |
| 3. Average of the two models | no training | +0.035 on validation days, **+0.009 on test folds**: not kept | §4.8 |
| 4. A network with memory (CRNN) | three versions | +0.031, then **+0.006**: not kept | §4.7, §4.8 |
| 5. Three more weeks of data | same CNN | 0.847, then 0.869 for the delivered training, but 0.848 on average over six trainings: **no clear gain** | §4.1, §4.5 |
| 6. Training on its own false alarms, motion and noise channels | four versions | +0.041, then **+0.002**: not kept | §4.12 |
| 7. Held-out days | 4 whole days, read once for this result | **0.808** (59 of 73) at 0.60 false alarms per hour | §4.13 |
| **Second approach** (started from the raw data after step 3, while steps 4 to 7 were carried through) | | | |
| 8. New data and labels | whole days, then every hour with a propeller or a helicopter; 5° instead of 15°; three labels; new background, new splits; 12 closed test days | about 8,000 passages per training fold | [`4_data_and_preprocessing.md`](4_data_and_preprocessing.md), R59 to R83 |
| 9. From one line to a first CNN | constant, strongest line, logistic regression, boosted trees on 37 features, CNN | 0.000, 0.038, 0.246, 0.641, then 0.740 (first alarm rule) | entries 1 to 7, 11 |
| 10. One alarm rule, and the two approaches on the same days | a common way to count; the first network trained on the new data | about three quarters of the lead of the first new CNN come from data, labels, preprocessing and training, one quarter from the network and its inputs | entries 12 to 17, 26; §10 |
| 11. Experiment loop | one idea at a time; a network that reads a sequence; 1 Hz spectrograms | 0.817 to 0.829 for one network, 0.877 for an average of four | entries 18 to 31 |
| 12. New recipe | weights on the clearest seconds, logarithmic frequencies, harder examples with a long training, direction maps | **0.910**: 85.7% of the passages at 1 false alarm per station-day | entries 32 to 47 |
| 13. What is still missed | short passages, broken tracks, four last trainings | limits of the labels; no further gain from a larger CNN, a CRNN, hidden direction maps or a longer training | entries 48 to 53 |
| 14. Test days | model, thresholds and calibration frozen, then 12 whole days scored once | **0.889** (0.812 to 0.939), against 0.910 on validation | entry 54 |

The numbers of steps 2 to 7 and those of steps 9 to 12 do not follow the same rules (§10.0). To see the progress on one scale, use the next table.

### 0.2 The same days for everyone

26 whole days, 598 passages, one alarm rule, the same seconds for every model. Each day is scored only by networks that did not train on it. Score: mean share of the passages found at
1, 2, 5, 10 and 20 false alarms per station-day.

| Model | Found at 1 per day | Found at 5 per day | Score | Gain over the step before |
|---|---|---|---|---|
| First approach, CNN as delivered | 24% | 57% | 0.533 | |
| Same network, with the new data, labels, preprocessing and training | 52% | 76% | 0.722 | **+0.188** |
| New CNN, with its own inputs | 67% | 81% | 0.790 | +0.069 |
| Four networks at 1 Hz, 30 s mean | 77% | 87% | 0.858 | +0.068 |
| **Final model** | **83%** | **91%** | **0.891** | +0.033 |

![The same days for everyone](figures/v1_to_v2_steps_same_days.png)

Details, intervals and limits: §10.3.4. The choices of the second approach were made on validation days that include these 26, so its scores are a little
optimistic. It also trained on days close to them, and the first approach on few of the same months: part of the gain may be a better cover of the seasons (§10.3.6). The only numbers on days never used for a choice are those of step 7 and step 14.

### 0.3 Where the ceiling of the first approach came from

- **At the rate where it was tuned, about 1 false alarm per hour, three attempts gave no provable gain** on the test folds: an average with the trees (+0.009), another network
  (+0.006), a training on its own false alarms (+0.002).
- **What surrounds the network counted for more than the network.** The same architecture with the new data, labels, preprocessing and training gains 0.188 on the common days, about
  half of the final gain (entry 26). The test does not separate these four. The second approach has at least twice as many passages at the same elevation (our estimate), also those
  between 5 and 15°, other negatives, a background taken away on finer bins, and another training.
- **One piece was measured alone:** without the extra hours (passages, negatives and days together), the new CNN loses 0.079 (0.059 to 0.103) under the common rule (entry 3, `runs.csv`).
- **Changes of the inputs alone gave 0.01 to 0.02 each** in the second approach: 1 Hz bins +0.011 (entry 29), logarithmic frequencies +0.012 (entry 38), direction maps +0.022 for one of
  the two networks (entry 44).
- **The network counts too.** The new CNN, with its own inputs, adds 0.069. And at 1 to 20 false alarms per day, where the final checks did not look, the CRNN of the first approach was above
  its CNN: 0.559 against 0.510 on the test folds (`artifacts/tables/v1/26_weeks/research/curves_26w/det_test.csv`, one training each, not tested).

---

# Part 1. First approach

Package [`acras_v1`](../src/acras_v1/). Sources are given for each fact; no data file, score cache or sealed table was opened to write this part.
Dataset numbers already in `4_data_and_preprocessing.md` are cited, not copied in full. Newest ruling wins where rulings differ.

**Source keys**

| Key | File |
|---|---|
| [Rn] | `report/5_decisions.md`, ruling n |
| [L …] | ledger `.superpowers/sdd/2026-11-26-acras-prop-detector/progress.md`, kept outside git |
| [DS] | `report/4_data_and_preprocessing.md` |
| [spec §] | `docs/v1_design/detector_design.md` |
| [crnn-spec §] | `docs/v1_design/crnn_design.md` |
| [hn-spec §] | `docs/v1_design/hard_negatives_design.md` |
| [plan Tn] | `docs/v1_design/detector_plan.md`, Task n |
| [crnn-plan], [hn-plan] | `docs/v1_design/crnn_plan.md`, `docs/v1_design/hard_negatives_plan.md` |
| [rp §] | `docs/v1_design/three_aircraft_types_plan.md` |
| [rb §] | `docs/runbook.md` |
| [config] | `src/acras_v1/config.py` at 40503be |
| [res/…] | `results/…` in the main clone (laptop). In this repository: `res/r3km_core`, `res/coarse_threshold` and `res/_before_r54` are `core_3km`, `core_5km_coarse_threshold` and `core_5km_refined_threshold` of `artifacts/tables/v1/26_weeks/`, and `res/research` is its `research/` |
| [kuma/…] | job files fetched from Kuma: the job folder `r54/…`. Their tables are in `artifacts/tables/v1/29_weeks/` |
| [git h] | commit h (`git log`) |

---

## 1. Timeline

The steps in their order. Two more came after this table was written: the x22 arms (§4.12) and the held-out days (§4.13).

| Step | Name | What was done | Sources |
|---|---|---|---|
| 1 | Data audit, design | Data audit (flights of 2026-07-18 and 2026-11-24, 9 aligned passes, ~470 days of coverage probes); design spec | [spec header] |
| 2 | Pipeline, part 1 | Spec and plan committed (d11c047, 4311ac3). Tasks 1-13 implemented: config, sonic parsing, API client, aircraft types, geometry, flights/passes, meteo, sound slots, quality gate, labels, delay calibration/audibility, background (hum removal, noise maps, sweep), dataset/folds. Plan amended after an mle-workflow audit (b5902af: R6 val days, R7 quality report). Rulings R1-R32 made during Tasks 1-13. Runbook (7d6325b). | [git], [R1-R32] |
| 3 | Label fixes | OTHER label blocked near other-class aircraft (4b94382); negative quotas decoupled from jet windows (9a5be28, R32); calibrate progress log; missing-noise-map warning; runbook per-station checks; IAV kickoff guidance added to spec (dc70ef4) | [git] |
| 4 | Data run | Data run on one laptop (runbook §1-5). Quality gate outcome: R33 (coverage rule), R34 (eval/robustness days). First 10 study weeks gave 1,174 PROP windows → R35 adds 16 weeks (26 in total); the first two added June 2025 weeks had no flight data and were swapped for August 2026 weeks (9d7408f). Data summary committed (a9eb02c, 1a12192). Rulings R1-R32 published (5cdb8d6). | [DS], [R33-R35], [git] |
| 5 | First models, first cross-validation | Tasks 14-17 (features + HGB baseline, evaluation, detector/`predict`, CNN) with azimuth fixes (R36) and noise-density switch (R37); 5 week-grouped folds (R38). Task 18 (CV, transfer, final training) implemented, reviewed, two hardening rounds (18b-1, 18b-2), final fix wave (R39-R42, 9b9d81a), merged. First real CV runs on the 3 km core (baseline, CNN). IAV meeting transcript (c80e761) → R43 5 km core; implemented and reviewed (a88341e…034b97e), merged. R43 rerun started. Three-type research workflow launched (8 agents). | [git], [R36-R43], [L Task 18 entries] |
| 6 | 5 km core, finer thresholds, analyses | R43 rerun finished (CV, final bundles, 8 transfers) → R44 (d4ad436). Research harness merged (a61efaf). X0 (harness check G0b passed). X3 seeds 1-2 done. Stage 0 tools built and reviewed. Coarse threshold grid found to leave FA budget unused → R45 (0ad671b, 4989e87, de2adef), rerun finished → R46 (336d7b0). Stage 0 analyses X1, X2, X4 on val days (complete). | [L], [R44-R46] |
| 7 | Average of two models | Seeds 3-4 and noise bar (done). X5 passes W-screen. R47 registered (dab4d0c); W-final read → X5 fails (R48, 0967346). R49: X9/X10 skipped (8deb962). | [L], [R47-R49] |
| 8 | Sequence model (CRNN) | R50: SCITAS cluster allowed (4730827). CRNN design (120 s, then limited to 20 s), detection curve and Platt calibration added, plan (3cb5a5d). CRNN plan Tasks 1-5 built by agent workflows (two network failures); whole-branch review fix c0aa2df (R51). x20_crnn fold 0 started. | [git], [R50-R51], [L] |
| 9 | Three more weeks, false alarms | x20 variants done; W-screen → R52 (a5fd31c); W-final → CRNN fails (R53, 240706f). Bundles Platt-calibrated, detection curves written. R54: three study weeks added (602124e); part 1 download; May val day moved (5d178a0). Task 20 code merged (e922293). Part 2 moved to Kuma. False-alarm analyses (profile, review pack, per-station threshold, flight-data attribution, airport axis). Hard-negatives/motion design (1b69955…6ed1523), plan (ab7970d), implementation, R55/R55a, merged 40503be. Kuma stage 1 (jobs 5234382 failed, 5234486 cancelled, 5234935 done); torch rebuilt for CUDA 12.6; stage 2 submitted (5239561). | [git], [R52-R55a], [L] |
| 10 | Rebuild on the GPU cluster | Stage 2 done and read. Stage 3 (x22 arms) on hold; this record requested. | [L] |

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

| Version | Summer weeks (Mondays) | Winter weeks | Weeks | Source |
|---|---|---|---|---|
| Plan | 2025-08-11, 08-18, 08-25, 2026-07-13, 07-20 | 2026-01-12, 01-19, 01-26, 02-02, 02-09 | 10 | [plan T1] |
| R35 (rejected draft) | incl. 2025-06-02, 06-09 | | | [git 9d7408f]: no flight data before 2025-06-15 → replaced by 2026-08-03, 08-10 |
| R35 | + 2025-06-16, 06-23, 07-07, 07-21, 07-28, 08-04, 2026-08-03, 08-10 | + 2025-10-13, 11-10, 11-24, 12-08, 12-22, 12-29, 2026-01-05, 03-16 | 26 (13 + 13) | [R35] |
| R54 | + 2026-05-25 | + 2026-04-13, 2026-09-14 | 29 (14 + 15) | [R54], [config] |

- Why R35: 10 weeks gave 1,174 PROP windows, under the 3,000 target [R35].
- Why R54: supervisors had been told "one week per month across all 12 months"; the 26 weeks covered 9 months (none in April, May, September). User decisions "keep HGB, add the 3 months after Task 20", then "1 and 2 now" and "A" (add now; Task 20 once, afterwards) [R54].
- Season = summer if month in 5-8, so 2026-04-13 and 2026-09-14 are winter weeks, 2026-05-25 a summer week [config], [R54].
- Val days: one continuous day per study week (Wed or Sat), 29 after R54; list in [config]. R54 new val days 2026-04-15, 2026-05-30 (the Wednesday 05-27 failed at both stations), 2026-09-16 [config], [git 5d178a0].
- Eval days: 2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21. Robustness days: 2026-07-29, 2026-08-01 (Tannay fault) [R34]. Plan had 2026-07-29 and 08-01 as eval days [plan T1].

**Failing val station-days (`acras-v1 quality` exit 1)**

| Stage | Count | Days | Source |
|---|---|---|---|
| R34 + R35 (26 weeks) | 14 | listed in [DS] Quality gate table | [DS], [R34], [R35] |
| After R54 part 1 | 18 | the 14 above + ACRAS1-8 2026-05-30 (coverage 91.1 %); ACRAS2-8 2026-05-30 (fault), 2026-04-15 (fault), 2026-09-16 (coverage 95.1 %) | [kuma/quality2.log] |
| Replaced, also failing | | 2026-05-27: ACRAS1-8 91.8 %, ACRAS2-8 fault → Saturday 2026-05-30, which also fails at both; accepted as R35 did | [kuma/quality.log], [L] |

**Study station-days dropped (fault) and labelled**

| Version | ACRAS1-8 | ACRAS2-8 | Source |
|---|---|---|---|
| 26 weeks: dropped | 14 (all of 2025-06-16 to 06-29) | 34 (5 in 2025-06, 3 in 2025-08, 3 in 2025-12, 1 in 2026-03, 8 in 2026-07, all 14 of 2026-08) | [DS] |
| 26 weeks: labelled | 168 | 148 | [DS] |
| R54 new weeks | all 21 days labelled | April: 1 day labelled (6 days fault); May: 0 (7 fault); September: 5 of 7 labelled (2026-09-18 and 09-20 dropped by the fault check, fault = True [kuma quality.parquet]; 10 empty ACRAS2-8 sound responses 2026-09-14 13:18 to 09-17 18:35 UTC) | [L], [kuma/download_sound.log] |
| 29 weeks: labelled | 189 | 154 (343 station-days in all) | [kuma/snapshot_after_s2/label_seconds.csv] (seconds / 86,400), [L] |

### 2.3 Downloads

| Item | 26 weeks | R54 addition | Source |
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
- Pass-level separability probe (isolated passes ≤ 3 km, 21 s around CPA): macro-F1 0.950; PROP-vs-JET AUC 0.990 (3 classes) / 0.989 (binary); 3-5 km PROP-vs-JET AUC 0.982; top feature prominence of the strongest 35-200 Hz line [rp §2], [L].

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
| R43 (5 km core) | −1.0 / −1.0 (byte-identical fit) | 2,650 / 21,449 | 1,533 (1,272 / 261) | [DS], [R43] |
| R54 stage 1 | −1.0 / −1.0 | 2,853 / 22,246 | 1,703 (old weeks 1,274 / 262; new weeks +153 / +14) | [kuma/snapshot_after_s1], [kuma/compare_s1.py output] |

- Delay fit: PROP/JET passes and seconds within `calib_km` = 3 km; fallback false at both stations [R43], [DS].
- Audibility rule (R43 final, 034b97e): every PROP pass whose 1 s track enters the 5 km core; 10 agreeing seconds (azimuth within 10°, or elevation/level when overhead ≥ 60°) out of 90 s centred on CPA; seconds in a noise-map background cell (density ≥ 1e-3) left out. Chance-audible on synthetic mute passes 2.5-4.0 % (60 m/s) and 1.0-3.5 % (40 m/s), 1 to 4.9 km; pre-R43 rule 3.0 % and 28.5 % at 1 km [R43].
- Audibility flag cleans training labels only; evaluation truth is geometric [spec 6.9], [rp §2 code fact 2].

### 2.7 Labels

**Classes:** 0 NONE, 1 PROP, 2 OTHER (JET or HELI), 3 UNSURE (excluded from training) [rb §5], [spec 6.5].

| Parameter | Plan | R43 onward | Source |
|---|---|---|---|
| Core radius | 3 km, all classes | PROP 5, JET 5, HELI 3 km; no other class makes a core second | [plan T1], [R43] |
| Outer radius | PROP 5, HELI 5, JET/OTHER/UNKNOWN 10 km | PROP 7 km; others unchanged | [plan T1], [R43] |
| Ground outer radius | 5 km | unchanged | [R43] |
| Elevation cut-off | 15° | unchanged | [config] |
| Margin | 10 s | unchanged | [config] |
| Truth PROP arrival radius | 10 km | unchanged | [R43] |
| Slot / fit radii (pinned) | | `slot_prop_km` 5, `slot_other_km` 3, `calib_km` 3 | [R43] |

- Why R43: IAV meeting transcript (c80e761): "travailler sur des signaux à moins de 5 kilomètres … Au-delà, le rapport signal-bruit est trop mauvais", "Pour les jets, c'est 5 kilomètres. Pour les hélicoptères, il faudrait peut-être descendre à 2, 3."; user ruling "5 km training radius" [R43]. Earlier audit: props audible to ~2.6 km, not at ≥ 3.7 km (set the first 3 km core) [spec 6.5].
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

- R54 effect on the 26 old weeks: every class within 0.2 %; one station-week moved > 5 %: ACRAS2-8 2025-12-08 PROP 450 → 391 s. New weeks add PROP 1,589 s (ACRAS1-8) and 2,072 s (ACRAS2-8), +7.6 % in total [kuma/compare_s1.py output], [L].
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

| Version | ACRAS1-8 PROP | ACRAS2-8 PROP | PROP total | All windows (NONE / PROP / OTHER) | Source |
|---|---|---|---|---|---|
| 10 weeks, 3 km | | | 1,174 | | [R35] |
| 26 weeks, 3 km | | | 3,932 (466 MB) | | [DS] |
| 26 weeks, 5 km (R43) | 2,231 | 7,110 | 9,341 | 74,728 (46,705 / 9,341 / 18,682) | [DS] |
| 29 weeks (R54) | 2,549 | 7,444 | 9,993 | 79,944 (49,965 / 9,993 / 19,986) | [kuma/snapshot_after_s2/windows.csv] |

- R54 old weeks unchanged except ACRAS2-8 2025-12-08 (PROP 93 → 81, NONE 465 → 405, OTHER 186 → 162: the one inaudible change) [kuma/snapshot_*/windows.csv], [L].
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

- 5 groups; within each season, study weeks in date order go round-robin to groups 0-4 [R38]. Fold k: test group k, val group (k + 1) mod 5, training = the other 3 [src/acras_v1/dataset.py `fold_split`].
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
| Refined search (from R45) | + 50 values between last pass and first fail, 2 rounds; float32 snapping; Python-float comparison | [R45] |
| Why R45 | coarse grid used ~63 % of the CNN's 1 FA/h budget on val (~37 % CNN / 26 % HGB unused), ~0.05 recall left | [R45], [L] |
| CV FA/h | measured on test-slot seconds, not continuous days; continuous FA/h comes from held-out days | [plan T18], [R46] |

### 3.3 Events, matching and metrics

| Item | Value | Source |
|---|---|---|
| Events | runs of scores ≥ threshold; merged over gaps ≤ 5 s; min length 3 s; match tolerance ± 10 s | [config] |
| Outcomes | hit, hit_at_range (PROP at 5-10 km), wrong_type (JET/HELI), untracked (sweep source, no ADS-B), false_alarm | [spec 6.9] |
| recall_core | scorable airborne PROP passes with CPA ≤ 5 km and ≥ 15°; hit = an event touching the pass's 10 km arrival interval ± 10 s; ≥ 50 % of seconds scorable | [spec 6.9], [config], [rp §5] |
| Bands | 0-3 / 3-5 / 5-10 km (R43); band columns count every scorable PROP pass in the band, any elevation | [R43], [src/acras_v1/evaluate.py `_band_counts`] |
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

### 3.5 Held-out evaluation (Task 20, results §4.13)

- `evaluate-days` on eval days and robustness days, rows per station x day x period; day/night partition: passes by CPA, events by start (4bf1b7e); runs once (refuses rerun without `--force`) [plan T20], [git 4bf1b7e], [L].
- Headline held-out numbers at the validation threshold; "recall at 1 FA/h read off the held-out curve" reported separately [plan T20].

### 3.6 Detection curve and readable scores

- Curve: recall_core (%) against false alarms per 24 h (1 to 1000, log), pooled over folds; per level each fold keeps the last candidate before its FA/day first exceeds the level (R51 (3); replaced "lowest candidate at or under the level", because event merging makes FA non-monotone in the threshold) [R51], [crnn-spec §8].
- Platt scaling (logistic fit on the model logit of "second inside a core PROP pass", on the threshold days), applied in `predict` only; events, thresholds and metrics stay on raw scores (R51 (1): a float32 calibrated score can tie with the calibrated threshold) [R51].

---

## 4. Training runs and readouts

### 4.1 Cross-validation runs (`acras-v1 cv`), pooled over 5 folds

All on test-group slots; thresholds on val days. "FA" = false_alarm + wrong_type.

| # | Model | Data | Threshold | Mean recall ± SD | Mean FA/h ± SD | Pooled recall (hits / core) [95 %] | Pooled FA/h [95 %] | FA (wrong_type) | Untracked | Hit at range | Mean precision worst / likely | Code | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | HGB | 26 w, 3 km | coarse | 0.685 ± 0.102 | 0.67 ± 0.34 | 0.687 (1,180 / 1,717), no CI row | 0.67 (1,450 / 2,176 h) | 1,450 (1,171) | 46 | 1,107 | 0.648 / 0.655 | e6d9a7f | [R42], [res/r3km_core/cv_baseline.csv] |
| 2 | CNN | 26 w, 3 km | coarse | 0.886 ± 0.040 | 0.58 ± 0.18 | 0.883 (1,516 / 1,717) [0.867, 0.897] | 0.56 [0.53, 0.59] | 1,218 (1,044) | 26 | 1,475 | 0.721 / 0.725 | after fix wave (9b9d81a) | [L], [res/r3km_core/cv_cnn.csv] |
| 3 | HGB | 26 w, 5 km | coarse | 0.676 ± 0.061 | 0.76 ± 0.19 | 0.678 (1,577 / 2,326) [0.659, 0.697] | 0.74 [0.70, 0.77] | 1,605 (1,395) | 63 | 762 | 0.615 / 0.624 | 034b97e | [R44], [res/coarse_threshold/cv_baseline.csv] |
| 4 | CNN | 26 w, 5 km | coarse | 0.778 ± 0.031 | 0.56 ± 0.10 | 0.781 (1,816 / 2,326) [0.763, 0.797] | 0.55 [0.52, 0.58] | 1,197 (1,063) | 30 | 889 | 0.715 / 0.720 | 034b97e | [R44], [res/coarse_threshold/cv_cnn.csv] |
| 5 | HGB | 26 w, 5 km | refined | 0.709 ± 0.065 | 1.06 ± 0.18 | 0.715 (1,663 / 2,326) [0.696, 0.733] | 1.05 [1.01, 1.09] | 2,282 (1,978) | 84 | 856 | 0.554 / 0.563 | de2adef | [R46], [res/_before_r54/cv_baseline.csv] |
| 6 | CNN | 26 w, 5 km | refined | 0.844 ± 0.026 | 0.86 ± 0.12 | 0.847 (1,971 / 2,326) [0.832, 0.861] | 0.86 [0.82, 0.90] | 1,864 (1,664) | 30 | 978 | 0.649 / 0.652 | de2adef | [R46], [res/_before_r54/cv_cnn.csv] |
| 7 | HGB | 29 w, 5 km | refined | 0.730 ± 0.054 | 1.05 ± 0.17 | 0.732 (1,817 / 2,483) [0.714, 0.749] | 1.055 [1.015, 1.098] | 2,491 (2,155) | 86 | 1,020 | 0.569 / 0.577 | 40503be (Kuma) | [kuma/s2/cv_baseline.csv] |
| 8 | CNN | 29 w, 5 km | refined | 0.867 ± 0.023 | 0.90 ± 0.22 | 0.869 (2,157 / 2,483) [0.855, 0.881] | 0.907 [0.869, 0.946] | 2,140 (1,916) | 35 | 1,182 | 0.655 / 0.659 | 40503be (Kuma, torch 2.14.1+cu126) | [kuma/s2/cv_cnn.csv], [L] |

- Scored test-slot hours: 2,175.66 h (26 weeks), 2,360.22 h (29 weeks) [res/…/cv_*.csv], [kuma/s2/cv_*.csv].
- Runs 1-2 (3 km) and 3-8 (5 km) count different core passes and are not comparable [R43], [R44]. Runs 1-2 archived in `results/r3km_core`; runs 3-4 in `results/coarse_threshold` and `results/_before_r45` (identical files); runs 5-6 in `results/_before_r54` [L], [R46], [L R54].
- R45 per-fold change: CNN +0.04 to +0.09, HGB +0.02 to +0.09; test-slot FA/h CNN 0.55 → 0.86, HGB 0.74 → 1.05 [R46].
- R54 vs R46: CNN pooled 0.847 → 0.869, FA/h 0.857 → 0.907, every fold up (+0.004 to +0.055); HGB 0.715 → 0.732, FA/h 1.049 → 1.055 [L]. Fold groups differ between the two (§3.1).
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

### 4.3 Transfer runs (`acras-v1 transfer`), 26 weeks, 5 km core, coarse thresholds

Run in the R43 chain; not rerun after R45 or R54 (`_before_r54` copies are identical to `coarse_threshold`) [L], [res/coarse_threshold/transfer_*.csv], [res/_before_r54/transfer_*.csv].

| Train → test | CNN pooled recall [95 %] | CNN FA/h [95 %] | HGB pooled recall [95 %] | HGB FA/h [95 %] | Core passes |
|---|---|---|---|---|---|
| summer → winter | 0.661 [0.635, 0.686] | 0.45 [0.41, 0.49] | 0.517 [0.490, 0.545] | 0.37 [0.34, 0.41] | 1,280 |
| winter → summer | 0.836 [0.812, 0.857] | 1.79 [1.71, 1.88] | 0.770 [0.743, 0.794] | 2.24 [2.15, 2.34] | 1,046 |
| ACRAS2-8 → ACRAS1-8 | 0.639 [0.605, 0.673] | 0.45 [0.42, 0.49] | 0.486 [0.451, 0.521] | 0.23 [0.20, 0.26] | 768 |
| ACRAS1-8 → ACRAS2-8 | 0.581 [0.556, 0.605] | 3.31 [3.20, 3.43] | 0.301 [0.279, 0.324] | 0.89 [0.83, 0.95] | 1,558 |

- R44 record: a threshold chosen on the quieter side (winter, Sauverny) overshoots the 1 FA/h cap 2-3x on the busier side [R44].
- CNN ACRAS1-8 → ACRAS2-8 per fold FA/h 1.02, 0.63, 3.50, 5.76, 7.39 [res/coarse_threshold/transfer_cnn_ACRAS1-8_to_ACRAS2-8.csv].

**R54 rerun (29 weeks, refined R45 threshold rule; Kuma jobs 5319051 and 5319052, code 40503be, 38-45 min per direction)** [artifacts/tables/v1/29_weeks/transfer_*.csv]

| Train → test | Core passes | CNN pooled recall [95 %] | CNN FA/h [95 %] | HGB pooled recall [95 %] | HGB FA/h [95 %] |
|---|---|---|---|---|---|
| summer → winter | 1,393 | 0.691 [0.667, 0.715] | 0.51 [0.47, 0.55] | 0.569 [0.543, 0.595] | 0.59 [0.55, 0.63] |
| winter → summer | 1,090 | 0.850 [0.827, 0.870] | 2.55 [2.45, 2.65] | 0.793 [0.768, 0.816] | 2.22 [2.12, 2.31] |
| ACRAS2-8 → ACRAS1-8 | 875 | 0.783 [0.754, 0.809] | 0.65 [0.60, 0.69] | 0.539 [0.506, 0.572] | 0.29 [0.26, 0.32] |
| ACRAS1-8 → ACRAS2-8 | 1,608 | 0.733 [0.710, 0.754] | 8.47 [8.30, 8.65] | 0.397 [0.374, 0.422] | 1.66 [1.58, 1.74] |

- Per fold FA/h, CNN winter → summer 4.22, 1.67, 1.80, 1.80, 3.55; CNN ACRAS1-8 → ACRAS2-8 4.84, 1.69, 6.98, 26.46, 5.92 (HGB 1.64, 1.31, 0.93, 1.92, 2.94).
- In-domain reference (CV run 8): CNN 0.869 at 0.907 FA/h. A threshold set on the quieter domain (winter, Sauverny) overshoots the 1 FA/h cap on the busier one (2.5x summer, 8x Tannay for the CNN), as R44 found on 26 weeks; recall drops when training on the busier domain and testing on the quieter one.

### 4.4 Final bundles and calibration

| Data / threshold rule | `models/final` | CNN threshold | HGB threshold | Platt CNN (a, b) → calibrated threshold | Platt HGB (a, b) → calibrated threshold | Code | Source |
|---|---|---|---|---|---|---|---|
| 26 w, 5 km, coarse | CNN (select-final) | 0.99 | not recorded | | | 034b97e | [R44], [L] |
| 26 w, 5 km, refined | CNN | 0.9758 | 0.9441 | | | de2adef | [R46], [L] |
| same bundles, calibrated | CNN | 0.9758 | 0.9441 | (0.806, −5.49) → 0.075 | (1.197, −5.30) → 0.128 | | [L] |
| 29 w, 5 km, refined (Kuma) | CNN (CV means 0.867 vs 0.730) | 0.9642 | 0.9587 | (0.883, −4.652) → 0.149 | (1.195, −5.205) → 0.190 | 40503be | [L], [kuma/models/final_baseline/meta.json] |

- Archives: coarse-threshold bundles `models/_coarse_threshold`; pre-R54 bundles (final, final_cnn, final_baseline, calibrated) `models/_before_r54`; pre-calibration copy `task6/final_before_calibration` [R46], [L].
- Final bundles: train groups 0-3, threshold group 4 [plan T18], [R44].

### 4.5 Research harness runs (`python -m acras_v1.research.run`)

| Run | Code / data fingerprint | Settings | Split in table | Pooled recall_core (hits / core) | FA/h | Note | Source |
|---|---|---|---|---|---|---|---|
| x0_hgb | 5c58df9 / a3409b9c61608eb7 | HGB | test | 0.678 (1,577 / 2,326) | 0.738 | reproduces CV run 3 exactly (G0b passed); coarse thresholds | [res/research/x0_hgb.csv], [L] |
| x0_cnn (seed 0) | same | CNN | test | 0.781 (1,816 / 2,326) | 0.550 | reproduces CV run 4 exactly; coarse thresholds | [res/research/x0_cnn.csv], [L] |
| x0_cnn_seed1 | 5c58df9 | CNN seed 1 | test | 0.767 (1,785) | 0.521 | coarse | [res/research/x0_cnn_seed1.csv] |
| x0_cnn_seed2 | 5c58df9 | CNN seed 2 | test | 0.742 (1,727) | 0.513 | coarse | [res/research/x0_cnn_seed2.csv] |
| x0_cnn_seed3 | d90ef2d | CNN seed 3 | test | 0.840 (1,955) | 0.807 | code after the R45 merge (threshold rule not stated in the ledger) | [res/research/x0_cnn_seed3.csv] |
| x0_cnn_seed4 | d90ef2d | CNN seed 4 | test | 0.815 (1,895) | 0.902 | same | [res/research/x0_cnn_seed4.csv] |
| x20_crnn | c0aa2df | GRU hidden 64, unidirectional, encoder 32 ch, dropout 0.1 | val | 0.865 (275 / 318) | 0.839 (daytime 0.994) | W-screen fail | [res/research/x20_crnn.csv], [res/research/stage0/pair_readouts_x0_cnn_x20_crnn_val.csv] |
| x20b_crnn | c0aa2df | bidirectional, hidden 64, encoder 32 | val | 0.890 (283 / 318) | 0.817 (0.994) | registered (R52) | [res/research/x20b_crnn.csv], [res/research/stage0/pair_readouts_x0_cnn_x20b_crnn_val.csv] |
| x20c_crnn | c0aa2df | bidirectional, hidden 128, encoder 64 | val | 0.896 (285 / 318) | 0.805 (0.994) | W-screen pass, not registered | [res/research/x20c_crnn.csv], [res/research/stage0/pair_readouts_x0_cnn_x20c_crnn_val.csv] |
| x0_cnn (R54) | git_sha f1b6319 / 550e9bf2279f0b2c | CNN | test | 0.853 (2,117 / 2,483) [0.838, 0.866] | 0.938 [0.900, 0.978] | same config as CV run 8, separate GPU training: 0.016 apart ("GPU run-to-run noise" per ledger) | [kuma/s2/x0_cnn.csv], [L] |
| x0_hgb (R54) | same | HGB | test | 0.732 (1,817 / 2,483) | 1.055 | identical to CV run 7 | [kuma/s2/x0_hgb.csv], [L] |

- Val reference for all stage-0 and CRNN comparisons: x0_cnn seed 0 on val days, 318 core passes, 1,069.25 scored h: recall_core 0.8585, causal 0.8553, FA/h 0.765 (all hours) and 0.991 (daytime, 714 FA / 720.23 h) [res/research/stage0/x4_transforms_x0_cnn_val.csv].
- X3 (3 seeds, test, coarse): seed SD 0.0194, S = 0.039, 3-seed mean 0.764 [L]. Caveat recorded: computed on test folds at coarse thresholds from 3 seeds; the plan wanted val and 5 seeds [L].
- Noise bar (5 seeds, val, refined thresholds): pooled recall_core 0.8585, 0.8648, 0.8616, 0.8491, 0.8522; SD 0.0065; S = 0.013; bar max(0.02, S) = 0.02; per-fold seed spread large (fold 0: 0.740-0.836) [L], [R47].
- CRNN laptop times: x20 fold 0 607 s, folds 1-4 2,205 s; x20b 3,116 s; x20c 4,257 s [L].
- **Noise bar on R54 (Kuma job 5319053; `research.run --exp x0_cnn --seed 1..4`, 4,785-4,877 s each; descriptive, no decision depends on it)**: pooled val recall_core seeds 0-4 0.857, 0.839, 0.851, 0.863, 0.857 (293, 287, 291, 295, 293 of 342); SD 0.0089, S = 2 SD = 0.018 (26 weeks: 0.013). Pooled test recall_core 0.853, 0.838, 0.839, 0.847, 0.840 (2,117, 2,081, 2,084, 2,103, 2,085 of 2,483), SD 0.0062; test FA/h 0.938, 0.854, 0.836, 0.912, 0.877. The CV run 8 CNN (same settings and seed 0, another GPU training) gave 0.869, above all five; over the six trainings the test mean is 0.848 (SD 0.012). With S = 0.018 the W-final bar max(0.02, S) stays 0.02 [artifacts/tables/v1/29_weeks/research/x0_cnn_seed*.csv], [kuma logs 34_x0_cnn_seed*.log].
- R54 x0_cnn bands (any elevation): 0-3 km 0.852 (1,611 / 1,891), 3-5 km 0.443 (967 / 2,184), 5-10 km 0.271 (468 / 1,724); x0_hgb 0.708, 0.411, 0.230 [kuma/s2/x0_*.csv].

### 4.6 Stage 0 analyses (val days only, no training; 318 core passes; code d90ef2d / 336d7b0)

**X1 false-alarm attribution and ceilings** [res/research/stage0/x1_*_val.csv], [L]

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
- Earlier smoke values (before the stage-0 review fixes) differ: excess CNN +0.011, HGB +0.025; FA rate ratio by rows/events 1.05 [0.72, 1.53] [L].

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

- An estimate "3-5 km recall ~0.49" made before X2 was refuted (0.857) [L].
- Rule M (mixing first if overlapped passes ≥ 0.05 below isolated) [rp §6]: overlapped 0.876 vs isolated 0.839 (CNN); X8 not run; rule-M verdict not written in the ledger.

**X4 score transforms (val)** [res/research/stage0/x4_*_val.csv]

| Model | Transforms tried | Selected | Change recall_core [CI] | Change causal | W-screen |
|---|---|---|---|---|---|
| CNN | mean3/5/10, median5, hyst1/2, min5/8 (causal), cmean5/11 (latency only), at match_tol 10 and 5 s | hyst1 | +0.009 [−0.019, +0.021] | +0.009 | fails (< 0.01) |
| HGB | same | mean3 | +0.000 [−0.024, +0.013] | +0.003 | fails |

**X5 score averaging (val, pooled; reference x0_cnn 0.8585 / 0.8553)** [res/research/stage0/x5_*_val.csv], [L]

| Pair | Method | recall_core | Change [CI], p_boot | Change causal | Per fold (core) |
|---|---|---|---|---|---|
| CNN + HGB | mean_logit | 0.893 | +0.035 [−0.012, +0.076], p 0.173 (Holm 0.52) | +0.025 | +0.041, +0.035, +0.040, −0.044, +0.078 |
| CNN + HGB | mean_prob | 0.858 | 0.000 [−0.069, +0.066] | −0.009 | |
| CNN + HGB | rank | 0.871 | +0.013 [−0.054, +0.070] | −0.003 | |
| CNN + seed 1 / 2 / 3 / 4 | mean_logit | 0.877 / 0.877 / 0.849 / 0.865 | +0.019 / +0.019 / −0.009 / +0.006 (mean +0.009) | +0.019 / +0.009 / −0.013 / −0.003 | |

- X5 mean_logit (CNN + HGB) val FA/h 0.784 all hours, 0.991 daytime; stations ACRAS1-8 +0.045 / +0.045, ACRAS2-8 +0.029 / +0.014 → passes W-screen [res/research/stage0/x5_average_x0_cnn_x0_hgb_val.csv], [L].
- The coordinator first wrote "no lever passes" (W-final criteria applied to val); corrected the next day to "X5 passes W-screen" [L], [L].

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
| Code | stage0 at 336d7b0 | c0aa2df |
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

### 4.9 Detection-rate against false-alarm curves (26 weeks, 5 km, R51 rule) [res/research/curves/det_*.csv], [L]

| Model | Split | Recall % at 1 / 2 / 5 / 10 / 20 / 50 / 100 FA per 24 h | Operating point (threshold rule): recall % @ FA/24 h |
|---|---|---|---|
| HGB (x0_hgb) | val (318 passes, 1,069 h) | 25.8 / 34.6 / 53.1 / 65.1 / 72.0 / 82.1 / 89.0 | 76.4 @ 21.7 |
| CNN (x0_cnn) | val | 32.1 / 38.1 / 59.1 / 76.1 / 84.0 / 93.7 / 96.9 | 85.8 @ 18.4 |
| CRNN (x20b_crnn) | val | 40.3 / 47.2 / 64.2 / 75.8 / 86.2 / 94.3 / 96.5 | 89.0 @ 19.6 |
| HGB | test slots (2,326 passes, 2,176 h) | 24.9 / 33.8 / 47.7 / 56.7 / 66.3 / 77.1 / 84.7 | 71.5 @ 25.2 |
| CNN | test slots | 23.8 / 31.5 / 51.4 / 69.8 / 78.8 / 90.1 / 95.1 | 84.7 @ 20.6 |
| CRNN | test slots | 29.5 / 42.0 / 57.0 / 71.1 / 79.7 / 89.6 / 94.5 | 85.4 @ 23.3 |

- Achieved FA/24 h at each level is below the target (for example CNN test at 10: 8.68) [res/research/curves/det_test.csv]. Test-slot FA/24 h counts slot hours, which are centred on passes [plan T18].

### 4.10 R54 rebuild (Kuma)

**Stage 1** (calibrate, label, noise-maps, calibrate, label; jobs 5234486 + 5234935): delay −1.0 / −1.0 s unchanged; fit passes 2,853 / 22,246; old-week labels within 0.2 %; inaudible as §2.6; new weeks as §2.2 and §2.7 [L], [kuma/compare_s1.py output].

**Stage 2** (job 5239561, 6 h 56 min): build-dataset, snapshot, CV HGB and CNN, train-final x2, select-final, calibrate-bundle x3, x0_cnn and x0_hgb, month breakdown [kuma/stage2.sbatch], [L]. Step times: build-dataset 3,293 s, snapshot 17 s, CV HGB 4,557 s, CV CNN 5,189 s, train-final HGB 472 s and CNN 451 s, select-final 10 s, calibrate-bundle 147-149 s each, x0_cnn 5,063 s, x0_hgb 4,532 s, month breakdown 935 s [kuma/logs/acras-r54-s2-5239561.out]. The CV CNN and x0_cnn have the same settings and seed but are separate GPU trainings: pooled test recall_core 0.869 vs 0.853 (0.016 apart); HGB is deterministic (0.732 both) [kuma/s2]. Results in §4.1 runs 7-8, §4.4, §4.5.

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

- A smoke test of the month-breakdown script on pre-R54 caches failed by design (truth extras against the new passes) [L Kuma uv/limits entry].

### 4.12 Stage 3: x22 arms (Kuma)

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

### 4.13 Task 20: held-out days (laptop, once)

Run on the main clone at a9ccc24 with the R54 bundles (`models/final_cnn` threshold 0.9642, `models/final_baseline` 0.9587), passes from R54 part 1, delay −1.0 / −1.0 s; `evaluate-days --model cnn` 247 s, `--model baseline` 205 s, `review-list` 2 s, `figures` 1 s [artifacts/tables/v1/held_out_days/held_out_run.log], [R57]. Eval days 2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21; robustness days 2026-07-29, 2026-08-01 (ACRAS2-8 fault), both stations, 191.4 scored hours on eval days. FA/h counts false-alarm and wrong-type events (untracked events apart).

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
- Flight-data check of those 14 (`scripts/analysis/v1/fa_aircraft.py heldout`, the §6.2 method: any tracked aircraft of any class within 15 km agreeing with the sound direction on at least half the seconds): 1 matches an aircraft of UNKNOWN class (1.6 km, 18° elevation, 53 % of seconds); 6 have aircraft within 15 km but none in the sound direction (median nearest 10.8 km); 7 have no aircraft within 15 km. Chance-level match rate 0.03. Median sound elevation 25° (none below 10°). By station and period: ACRAS1-8 day 2; ACRAS2-8 day 9, night 3 (all 3 night events without any aircraft within 15 km). By day: 2025-07-02 6, 07-19 4, 12-16 3, 2026-02-21 1 [results/fa_analysis/fa_aircraft_heldout_tol10.csv, local].
- Spectrogram pack for the user's visual check: `results/review/heldout_cnn/index.html` (the 14 events and 4 real propeller hits for comparison; local, not opened by the agent); verdicts not yet given.
- Figures: `report/figures/v1_detection_curve_held_out_days.png` (detection rate against false alarms per day, both models, validation-threshold points marked), `report/figures/v1_recall_by_distance.png`.
- Reference: CV test folds 0.869 [0.855, 0.881] at 0.907 FA/h (§4.1); the held-out 0.808 has Wilson interval about [0.70, 0.88].

### 4.14 Detection curves of every model (R58)

`python -m acras_v1.research.curves --runs ... --split val` and `--split test --unseal` (R51 first-exceed rule), drawn for the report by `scripts/analysis/v1/plot_curves.py` into `report/figures/v1_all_models_26_weeks.png` and `v1_all_models_29_weeks.png` (validation left, test right). 26 weeks: laptop, code 240706f (the 26-week caches need the 26-week fold layout; at the current code the truth check stops with "480 truth passes got no extras"), val 4 min, test 79 min; the HGB, CNN and x20b rows reproduce the first curves exactly. 29 weeks: Kuma job 5264882, code 40503be, val 807 s, test 4,609 s [artifacts/tables/v1/26_weeks/research/curves_26w], [artifacts/tables/v1/29_weeks/research/curves_29w], [R58].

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
| Energy-only CV (`acras-v1 cv --model energy`) | not run (no table, no ledger entry) | [plan T20 step 5], [res/] |
| X6 (M2 tonal/VLF HGB, M3 4-class HGB) | not run (no table, no ledger entry) | [rp §4] |
| X7, X8, X10-X18 | not run; stage 3 rebuilds dropped before the cutoff | [rp §8] |
| X9 / X9c / X10 | skipped by user ruling "skip X9/X10" (G1 "null expected"; short list closed and read; other teams build JET/HELI); typed-head code stays untested on real data; no HELI download | [R49] |
| X19 (3-seed re-run of a winner) | not run (no winner) | [R47] |
| Per-station threshold as an arm | not an arm (val readout only, §6.4) | [hn-spec §1] |
| x22b_cnn_hn_jet test readout | not a W-final (not the registered arm); its test curve opened for description only (§4.14) | [R56], [R58] |
| x22e_cnn_combo | not run (duplicate of a hard-negative arm) | [R56] |

---

## 5. Failures and changes made because of them

| # | What failed | Evidence | Change | Source |
|---|---|---|---|---|
| 1 | 24-complete-hour gate unreachable | ACRAS1-8 never 24 complete hours on 27 days; 2-5 dropouts of 2-6 min/day | coverage ≥ 99 % rule | [R33] |
| 2 | Summer eval days faulty | ACRAS2-8 Tannay fault on 2026-07-29, 08-01 | moved to robustness days; new summer eval days in 2025 | [R34] |
| 3 | Too few PROP windows | 10 weeks → 1,174 PROP windows (target 3,000) | +16 weeks | [R35] |
| 4 | First added June 2025 weeks empty | no flights before 2025-06-15 20:00 UTC | 2025-06-02, 06-09 → 2026-08-03, 08-10 | [git 9d7408f], [R35] |
| 5 | 13 folds too thin | test groups 88-597 PROP windows, 2-4 val station-days | 5 groups round-robin | [R38] |
| 6 | Absolute bearing leaked | argmax of a quiet second = bin 0 (north); tied bins made azimuth features change under rotation in a third to a half of real windows | tie-aware peak, rotation anchored on first peaked second, NaN features without peak; checked on 31,445 windows | [R36], [git 805ceb7, 78fa7b7, 336d848] |
| 7 | HGB crash on an all-NaN feature column | probe "window shape cannot be larger than input array shape" | baseline tolerates all-NaN columns | [L Task 18], [git bb6ace9] |
| 8 | CV test slots crossing midnight could overlap the val group / score dropped days | review I1 (0 of 7,756 real slots cross midnight: guard, not a live leak) | slot kept only if every day it touches is a selected test-group day; one held-out guard incl. robustness days and lead-in | [R41], [git e6d9a7f], [L ⚠️ items] |
| 9 | CV not resumable; flag runs would overwrite headline tables | final review I1, I2 | per-fold tables merged, `--folds`, flag suffixes, pooled row, NaN-fold refusal | [R40], [R42], [git 6c4bfe2] |
| 10 | 3 km training core too small vs IAV guidance | IAV transcript (5 km) | 5 km core PROP/JET, 3 km HELI; all labels/windows/CV regenerated | [R43] |
| 11 | Audibility check pinned to 3 km | 773 PROP passes at 3-5 km (≥ 15°) labelled without audibility check | audibility over 5 km core (c693a3c) | [L R43 C1] |
| 12 | Distance-dependent audibility window | chance-audible 44-56 % on mute close passes (c693a3c); review: 9-20 % (60 m/s) / 48-68 % (40 m/s) at 3.0-3.7 km; fixed background bearing passed every 3-5 km mute pass | fixed 90 s CPA window, noise-map seconds left out; chance 1-4 %; calibrate runs twice | [L R43 review], [R43], [git 034b97e] |
| 13 | Coarse threshold grid | ~37 % (CNN) / 26 % (HGB) of val FA budget unused, ~0.05 recall | refined search (R45); all CV, bundles regenerated (R46) | [R45], [L] |
| 14 | Refined value between float32 levels could breach the cap | fuzz: 208 of 300 adjacent-level cases | float32 snapping, Python-float comparison | [L], [git 4989e87] |
| 15 | Research plan review | 1 critical (overlap mixing on hum-relative dB gives NaN/−inf), 10 important (null design, chance hits, selection on test folds, single-label targets, …) | rp §11 changelog; mixing moved to raw power | [rp §11], [L] |
| 16 | Research runner review round 2 | test readout not sealed; per-fold SHA aborts; sampler confound; off-centre causal window | sealing, x9c control, overlap causal hit | [L], [git 5c58df9, 13cad19, a61efaf] |
| 17 | Stage-0 tools review | X4/X5 test readouts unsealed; X4 picked on readout split; hysteresis/min-duration read the future; 200-quantile grid quantised ceilings; null conditioning; FA rate by rows; 19 surviving mutants | fixes a0a4f4f, e11b72c, d90ef2d, 5a51699 | [L] |
| 18 | Truth extras bugs | 1 of 30,331 passes over midnight kept wrongly; 1,795 test truth passes of one fold without extras | 85d36a8, f3013a6; flight chaining 60 → 120 s (609f039) | [git] |
| 19 | Noise bar from 3 test seeds at coarse thresholds (S = 0.039) | plan wants 5 seeds on val | 5 val seeds: S = 0.013 | [L] |
| 20 | X5 averaging | val +0.035 → test +0.009 (p 0.44), FA/h above bound | not adopted; CNN stays | [R48] |
| 21 | Curve pick rule | FA non-monotone in threshold under event merging; old rule could pick a near-median threshold at 200-1000 FA/day | first-exceed pick | [R51], [git c0aa2df] |
| 22 | Calibration in `score_sound` could change events | float32 ties of calibrated score and threshold | calibration in `predict` only | [R51] |
| 23 | CRNN x20b | val +0.031 → test +0.006 (p 0.73), FA/h above bound | not adopted | [R53] |
| 24 | R54 May val day | 2026-05-27 failed at both stations; Saturday 05-30 also failed at both | accepted (R35 precedent) | [L] |
| 25 | Per-station threshold | CNN val recall 0.858 → 0.833 | not an arm | [hn-spec §1] |
| 26 | x22d registered as a no-op | CNN ignored `x.nd` | nd fed as a direction channel (8669f51); then values 1e-4 to 1e-3 left it near a no-op → channel x 8100 (f1b6319) | [R55a], [git] |
| 27 | Spurious elevation velocity | argmax of an all-zero second reads bin 0 | elevation velocity 0 where a second has no elevation mass | [R55a (d)], [git ba10896] |
| 28 | Kuma job 5234382 | no `uv` on compute nodes | binaries from `~/acras/repo/.venv/bin` | [L] |
| 29 | Kuma stage 1 6 h limit | step 4 would end ~18:10 after the 17:52 limit | 5234486 cancelled 16 min into step 4; 5234935 (12 h) resumed at step 4 | [L] |
| 30 | Kuma CUDA mismatch | torch 2.15.0+cu132 needs a newer driver than the nodes' CUDA 12.6: `cuda False` | Kuma venv torch 2.14.1+cu126 (checked on an L40S); laptop and uv.lock stay 2.15.0; stage scripts exit without CUDA | [L] |
| 31 | Kuma home quota | stage 3 job 5245390 stopped in x22c fold 4: `OSError: [Errno 122] Disk quota exceeded` (100 GB: data 31 GB, caches 68 GB) | pip cache (20 GB) deleted; fold 4 rerun alone (job 5250845), folds 0-3 kept | [R56a] |
| 32 | x22c_cnn_hn_all | val +0.041 → test +0.002 (p 0.72) | not adopted; R54 CNN stays | [R57] |

Code fixes before the first real run (Tasks 14-17 reviews): baseline val loss class-weighted (ae8f219); atomic bundle save (fd25d88); select-final refuses a partial CV table (3b89097); bundle save/load hardening (bb6ace9, 7078bf4, 3dfdb0a) [git].
Label/dataset fixes before the data run: OTHER blocked near untyped aircraft (3d4e8ee, R26) and near other-class aircraft (4b94382); delay fallback without evidence (1f34177); negative windows per station-week (ec67d2c, R31) then quotas decoupled from jet windows (9a5be28, R32) [git].

---

## 6. False-alarm investigation

All on continuous val days (1,069 h), pre-R54 caches, CNN at the R45 threshold unless stated [hn-spec §1], [L].

### 6.1 Profile (`fa/fa_profile.py`)

| Model | FA events | Per 24 h | Breakdown | Source |
|---|---|---|---|---|
| CNN | 473 | 10.6 | 76 % overlap a JET/HELI arrival window (chance level by seconds 60 %; X1 hour-matched null ~0.88 of rows), 21 % no tracked aircraft, 3 % untracked; ACRAS2-8 63 %; nearest jet ≤ 3 km 60 %; ≥ 2 jets 55 %; median length 11 s; median peak score 0.996 | [L], [hn-spec §1] |
| CRNN (x20b) | 545 | not recorded | +57 no-aircraft, +14 untracked vs CNN; early morning 02-05 UTC | [L] |
| HGB | 709 | not recorded | 265 no-aircraft; night 22-03 UTC; ACRAS2-8 | [L] |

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

- Matched vs chance: 36 % vs 4 % (jet/heli in truth), 7 % vs 2 % (no aircraft), 8 % vs 0.4 % (untracked); jets matched: 100 of 113 at ACRAS2-8 [hn-spec §1], [L].
- Of the 16 "left out": PROP 10-15 km 5, UNKNOWN 10, ground 1 [L].
- Unexplained (336, 71 %): median sound elevation 28°; 11 % below 10° (6 % at ACRAS1-8, 15 % at ACRAS2-8) [hn-spec §1].
- 20° tolerance: JET/HELI matches 121 → 129 (+4 on ground), chance 4 % → 9 % [L], [hn-spec §1].
- Replaces the earlier arrival-window time-shift estimate (12.5 % jet share), which could not see direction [hn-spec §1].

### 6.3 Airport axis (`fa/fa_axis.py`; absolute bearings for analysis only)

- ACRAS2-8: 88 of 100 jet-matched FAs from 30-150°; 128 of its 198 other FAs from 30-120° (the hn-spec's "30-150°" for these 128 is a misstatement: the per-sector counts 31 + 49 + 48 = 128 are the 30°, 60° and 90° sectors); ACRAS1-8: 22 jets, no dominant direction [hn-spec §1], [L].
- ACRAS2-8 val core PROP passes: 169 of 208 (81 %) in the same sector; CNN val recall 0.834 there, 0.795 outside [hn-spec §1].
- User concern (jets always on the same airport axis → hard negatives could overfit it); safeguards proposed A (cross-station check) / B (sector cap); chosen: airport-path guard on ACRAS2-8 propeller recall (6ed1523) [L], [hn-spec §1, §7].

### 6.4 Options 1 and 3 (user: "do options 1, 2, 3, 5")

- Option 1, review pack: 56 images (30 no-aircraft, 10 untracked, 10 jet-overlap FAs, 6 real propeller passes), `results/review/fa_val_x0_cnn/`, git-ignored, not opened by the agent; the user did not grade them and asked instead to use the flight data to determine their nature ("use the aircraft data to determine their nature"), which gave §6.2 [hn-spec §1], [L].
- Option 3, per-station threshold (R45 rule on each station's own val days): CNN pooled val recall_core 0.858 → 0.833 (ACRAS1-8 0.918 → 0.927, ACRAS2-8 0.827 → 0.784); HGB 0.764 → 0.761; CRNN 0.890 → 0.896. ACRAS2-8 spends 1.11 daytime FA/h under the pooled rule and holds two thirds of the core passes [hn-spec §1].
- Option 2 → arm x22d_cnn_nd; option 5 → hard-negative arms (§7) [L].

---

## 7. What was built for the last trainings of v1

| Item | What exists | Commit / ruling |
|---|---|---|
| Hard-negative mining | `models/hardneg.py`: round-1 model scores the training groups' whole val days; candidates = valid 20 s windows of NONE/OTHER labels without sweep flag, not sharing a second with a stored training window; per-station quota `hard_neg_ratio` 1.0 x PROP training windows (before reversal), highest score first, ≥ 20 s apart; pools `jet` (sound direction agrees with a tracked JET/HELI on ≥ half the seconds) and `all`; round 2 = fresh model, same seed; mined windows also time-reversed | 3b017a7, f3c34dd, 9f773a8; [R55], [hn-spec §5] |
| Motion channels (CNN) | azimuth-peak velocity (wrapped), elevation-peak velocity, azimuth-peak flag; 225 → 228 direction channels | 975ae53, ba10896; [R55a (d)] |
| Noise-density channel | `x.nd` as one more channel (226; 229 with motion), x 8100; CRNN refuses the flag | 8669f51, f1b6319; [R55a (a)] |
| Registered arms | x22a_cnn_mo, x22b_cnn_hn_jet, x22c_cnn_hn_all, x22d_cnn_nd vs the R54 x0_cnn; x22e_cnn_combo if ≥ 2 arms pass (added by a one-entry commit) | 0734cd2; [R55], [R55a (c)] |
| Screen and guards | W-screen + airport-path guard (ACRAS2-8 core passes with CPA bearing 30-150°, not down > 0.03; missing slice fails); `airport_path` and `fa_kinds` tables reported, not gated; arm cache flag check | b5b2c55, f3a9794; [R55] |
| Promotion path | `train-final --exp`, `select-final --exp ARM --force cnn --reason R5x --promote`, `calibrate-bundle`; Task 20 commands with `--exp` | 0734cd2, ad63139; [R55], [R55a (b)] |
| Stage 3 job | `stage3.sbatch`: x22a, x22d, x22b, x22c (5 folds each), each followed by `stage0 --pair … --split val`; run (§4.12) | [kuma/stage3.sbatch], [R56a] |
| Deadlines | if no arm wins or W-final is not read in time, the R54 CNN stays and is scored on the held-out days (Task 20) | [R55] |
| Task 20 code | `evaluate-days`, held-out curve (with FA/day), `review-list`, `figures`; supervisors' graph on eval days; day/night partition; refuses rerun without `--force`; 632 tests at merge | 597fbc2, 4bf1b7e, e922293; [L] |
| Typed-head research code | `x9_cnn3`, `x9c_cnn3_prop_only`, 4-class HGB; untested on real data | [R49] |
| Report limit stated in R55 | one station near an airport: transfer to another airport's geometry cannot be tested | [R55] |

Test suite size at merges: 313 (Task 18) → 357 → 384 (R43) → 434 (research harness) → 487 (R45) → 577 (stage 0) → 616 (CRNN) → 632 (Task 20) → 697 (hard negatives) [L].

---

## 8. Infrastructure

### 8.1 Machines

| Machine | Use | Facts | Source |
|---|---|---|---|
| Laptop (main) | downloads (API key never leaves it), all runs until the rebuild on Kuma (R54) | 8 GB RAM, ~28 GB free disk; PyTorch MPS; torch 2.15.0 | [spec 3.1], [L] |
| SCITAS Kuma | R54 rebuild (stages 1-2), stage 3 (x22 arms) and W-final | allowed by R50 (user: "these rules are changed"); account cs-433, partition l40s, 1 GPU, ≤ 8 cores/GPU, ≤ 5,900 MB/core (46G), data in private `~/acras` (700), never `/work/cs-433`; uv env Python 3.12.14 | [R50], [L], [kuma/stage*.sbatch] |

### 8.2 Kuma jobs

| Job | Content | Outcome | Source |
|---|---|---|---|
| 5234382 | stage 1 | FAILED: no `uv` on compute nodes | [L] |
| 5234486 | stage 1 (6 h) | 01_calibrate 10,063 s, 02_label 2,041 s (343 station-days), 03_noise_maps 319 s; cancelled 16 min into step 4 (6 h limit) | [L] |
| 5234935 | stage 1b (12 h), steps 4-5 + snapshot | COMPLETED 18:55 | [L], [kuma/stage1b.sbatch] |
| 5239561 | stage 2 (24 h limit) | COMPLETED, 6 h 56 min; CNN bundles record torch 2.14.1+cu126 | [L] |
| 5245390 | stage 3 (36 h limit), x22a, x22d, x22b, x22c | x22a 5,392 s + screen 495 s, x22d 5,150 + 494 s, x22b 12,194 + 539 s; FAILED in x22c fold 4 (disk quota) | [R56a] |
| 5250298 | stage 4 (afterok 5245390) | never started (dependency never satisfied), cancelled | [R56a] |
| 5250845 | stage 3c: x22c fold 4 + screen | COMPLETED 20:41-21:28 (2,308 + 488 s) | [R56a] |
| 5250846 | stage 4: arm choice, test readout, train-final | COMPLETED 21:28-22:32 (readout 1,573 s, train-final 2,279 s) | [R57] |

- Data copy: rsync dropped at 4.5 GB (ssh closed, rc 255), resumed with keepalives and 5 retries; complete (14,479 files, apparent sizes identical); `acras.duckdb*` excluded [L].
- Code: rsync from the main clone at e922293 (excludes .env, .claude, .venv, data, results, models, logs); updated to 40503be by git bundle (deps unchanged) [L].
- Kuma unreachable off campus without VPN; openrsync drops nanosecond mtimes (data fingerprint uses mtimes) [L].
- Delay fit on Kuma: about 3 h per pass over ACRAS2-8's 35,953 passes [kuma/stage1b.sbatch comment].

### 8.3 Laptop compute times

| Job | Time | Source |
|---|---|---|
| CV HGB, 3 km | 1,902 s wall, peak RSS 3.5 GB; threshold scan 1-1.7 min/fold | [L Real CV baseline] |
| CV CNN, 3 km | 2,200 s, 2.8 GB | [L] |
| R43 rerun | one night, about 10 h; 01_calibrate 52 min; 04_calibrate 4 h 38 min (CPU contention with the research workflow suspected); 05_label 17 min; build-dataset 21 min; CV HGB 31 min | [L] |
| X0 (HGB + CNN) | 78 min (09:18-10:36) | [L] |
| R45 rerun | done 17:03 (laptop slept ~13:00-14:06) | [L] |
| Stage 0 official | X1 alone 2 h 26 min; laptop slept 25 times 18:00-22:59 | [L] |
| CRNN variants | x20 47 min (607 + 2,205 s), x20b 52 min, x20c 71 min; pre-run estimate 70 / 75 / 115 min | [L] |
| R54 part 1 | 09:21-09:50: flights 165-190 s per week, meteo 4-5 s, passes 74 s, slots 2 s, sound 870 s, eval 212 s | [kuma/part1.out] |
| Test suite | 20 s → 55-59 s after Task 18; `test_cv` 40 s idle (target ~20 s, accepted) | [L Task 18] |

### 8.4 Tooling and workflow failures

- GitHub pushes failed on github.com:443 timeouts (R43 merged by a retry loop at attempt 3, 20:19) and several times because the active gh account was CI-only [L].
- Agent workflows: first CRNN integration aborted because the Bash 2 min default timeout was shorter than the test suite; T2/T5 builds and final review died on network `ENOTFOUND`; second workflow: all 6 agents died on `ENOTFOUND`; third (4 attempts per agent) completed 9/9 [L entries].
- Research fix agent could not write in its worktree (subagents inherit the session's pin) → patches applied by the coordinator [L].
- Supervisor rule: report is the students' own work; code produces tables and figures only, never report prose; no `report/main.tex` written by agents [crnn-plan Global Constraints], [L].

---

## 9. Open items

| Item | State | Source |
|---|---|---|
| Stage 3 (x22 arms), W-screen, registration, W-final | done: x22c registered, fails W-final; R54 CNN stays | [R56], [R57] |
| Task 20 real run (evaluate-days, review-list, figures) | done on the R54 bundles (§4.13); flight-data check of the 14 review-list events done; visual check in `results/review/heldout_cnn/` waits for the user | [R57] |
| R54 Kuma bundles and caches back on the laptop | models/final* and all result CSVs copied (`results/kuma_r54/`); data/interim and data/processed not copied | [L], [kuma/s2] |
| R54 addendum for the failing Saturday val day 2026-05-30 | written as R54a | [R54a] |
| `report/4_data_and_preprocessing.md` | updated to the 29-week (R54) state | [DS] |
| Transfer checks | R54 rerun done with the current threshold rule (§4.3) | §4.3 |
| Noise bar S on R54 data | done: S = 0.018 on val, test SD 0.006 (§4.5) | [R47] |
| Parked code item | per-fold CSV write not atomic: closed without a fix (user): no further `acras-v1 cv` run is planned, and a truncated fold row reads NaN and is refused by select-final | [L Task 18 residuals] |
| Deferred research code | `other_cls` label column; `target=` parameter in evaluate.py | [rp §9] |

### Conflicts between sources

| Topic | Source A | Source B | Newer / note |
|---|---|---|---|
| Station distance | 3.7 km [rp §7] | 3.8 km [plan T18] | rp is newer |
| R43 HGB pooled FA/h upper bound | 0.78 [L] | 0.7746 → 0.77 [res/coarse_threshold/cv_baseline.csv] | rounding; table value used |
| Wrong-type share of 3 km CNN false alarms | 86 % [L research workflow] | 1,044 / 1,218 = 85.7 % [rp §2], [res/r3km_core/cv_cnn.csv] | same quantity, rounded |
| CV FA events on val (CNN) | 377 FA events, 689 rows (daytime) [X1] | 473 FA events (all hours) [FA profile] | different bases, both recorded |
| Excess wrong_type over null | smoke: CNN +0.011, HGB +0.025 [L] | official: CNN +0.018, HGB +0.008 [res/research/stage0/x1_attribution_*_val.csv] | official (after review fixes) is newer |
| ACRAS2-8 non-jet false alarms by bearing | "unexplained ACRAS2-8 FAs 128/198 from 30-120 deg" [L axis check] | "128 of its 198 other false alarms come from one side (30-150 deg)" [hn-spec §1] | ledger is right: the 128 fall in the 30°, 60° and 90° sectors (30-120°); the hn-spec sentence is a misstatement (88/100 jet-matched FAs are the ones from 30-150°) |
| Unsure share expectation | runbook expects higher unsure share at ACRAS2-8 [rb §5] | measured higher at ACRAS1-8 (40.8 % vs 30.4 %) [DS] | measurement; [DS] explains it by station geometry |

---

# From one approach to the other

## 10. The two approaches side by side

The two approaches detect the same aircraft from the same two stations, with different rules, days and models. This section is the only place that puts their
numbers next to each other: read it before you quote one next to the other.

### 10.0 Warning: do not compare 0.869 with 0.910

They are not the same measure. Every line of this table changes the number.

| | First approach: 0.869 | Second approach: 0.910 |
|---|---|---|
| What it is | share of core passes found, at one threshold | mean of five shares of passages found, at 1, 2, 5, 10 and 20 false alarms per station-day |
| False alarms at that point | 0.907 per hour, about 22 in 24 h | 1 to 20 per station-day |
| Lowest aircraft counted | 15° above the horizon | 5° above the horizon |
| Days | test folds of 29 study weeks, in the stretches of sound chosen for download | 61 whole validation days |
| Passages | 2,483 | 1,422 |
| Threshold | chosen on other days than the scored ones | chosen on the scored days |
| Model | one CNN | mean of four networks, then a 30 s mean |
| Source | `artifacts/tables/v1/29_weeks/cv_cnn.csv`, row `pooled` | entry 47 |

How much the rules alone can move a number: on the same 26 days, the delivered CNN of the first approach gets 0.404 under the second approach's first alarm
rule, 0.533 under the common rule (entry 16), and 0.821 at its own threshold under the first approach's rules (entry 17). One model, one set of
days, three numbers.

Both are development numbers. 0.869 is the highest of six trainings of the same CNN, whose mean is 0.848 (§4.5). 0.910 comes
after 98 settings scored on the same 61 days, 65 of them in one round, so it is a little optimistic (entry 47).

**To compare the two approaches, use §10.3, with its limits.** The table of steps in §0.2 comes from there.

### 10.1 The rules of each side

These are the rules behind the two numbers above. "FA" is a false alarm. A station-day is 24 scored hours of one station.

| Rule | First approach | Second approach | Checked in |
|---|---|---|---|
| What is counted | **Core pass**: one pass is one aircraft around a station. It is split only where no position within 15 km came for more than 120 s | **Passage**: each unbroken stretch of seconds inside the zone. An aircraft that leaves and comes back makes several | `src/acras_v1/flights.py`, `src/acras_v1/evaluate.py`; `src/acras_v2/labels.py` |
| Radius | 5 km, straight line to the station | 5 km, straight line to the station | `src/acras_v1/config.py` (`core_km`); `src/acras_v2/config.py` |
| Minimum elevation | 15°, read at the closest approach | 5°, at every second of the passage | `src/acras_v1/evaluate.py` (`_truth_row`); `src/acras_v2/labels.py` |
| Altitude used | satellite (GNSS) height, barometric if it is missing | barometric, corrected with the sea level pressure, GNSS if it is missing | `src/acras_v1/flights.py` (`reduce_flight_batch`); `src/acras_v2/labels.py` (`build_tracks`) |
| Time of the sound | travel time of the sound, plus a fitted offset of -1.0 s at both stations | travel time of the sound, no offset | `src/acras_v1/geometry.py`, §2.6; `src/acras_v2/labels.py` |
| Forming an alarm | seconds at or above the threshold, joined when at most 5 s apart, kept from 3 s | the same since entry 18. Entries 1 to 13 used another rule: every run of consecutive seconds was an alarm | `src/acras_v1/evaluate.py` (`events_from_scores`); `src/acras_v2/evaluation.py` (`COMMON`) |
| Hit | the alarm touches the time when the aircraft is **within 10 km**, give or take 10 s | the alarm touches the passage (5 km, 5°), give or take 10 s | `src/acras_v1/evaluate.py` (`_match_event`), §3.3; `src/acras_v2/evaluation.py` |
| False alarm | one for each jet within 10 km or helicopter within 5 km that the alarm overlaps, plus one for each piece of 3 s or more without any known propeller, jet or helicopter | one per alarm, whatever it overlaps, made only of negative seconds more than 30 s away from a positive or don't-care second | `src/acras_v1/evaluate.py` (`_match_event`, `_FALSE`); `src/acras_v2/evaluation.py` (`TOLERANCE_S`) |
| Neither hit nor false | propeller between 5 and 10 km, or under 15° (`hit_at_range`). Also alarms without a tracked aircraft whose sound direction sweeps across the sky (`untracked`) | propeller between 5 and 10 km, or under 5°; aircraft of unknown type within 10 km; the 60 s before a track starts or after it ends near the station; holes of 10 min or more in the flight data. An alarm without a tracked aircraft is a false alarm | same files; `src/acras_v2/labels.py` (`LabelConfig`) |
| Passages left out | less than half of its seconds have a score | none of its seconds has a score | `src/acras_v1/evaluate.py` (`pass_outcomes`); `src/acras_v2/evaluation.py` (`_passage_levels`) |
| Threshold | the lowest one before daytime FA (06:00 to 22:00 UTC) exceed 1 per hour. Chosen on the fold's validation days, which are not the days of the result | for each rate, the lowest one before the FA exceed it. Chosen on the validation days that are scored | `src/acras_v1/evaluate.py` (`threshold_for_far`); `src/acras_v2/research/runs.py` (`_pick`) |
| Score | `recall_core`: share of core passes found at this threshold, with the FA per hour next to it | mean share of passages found at 1, 2, 5, 10 and 20 FA per station-day | `src/acras_v1/evaluate.py` (`summarize_outcomes`); `src/acras_v2/research/runs.py` (`score`) |
| Days of the headline number | 5 test folds over 29 study weeks: 203 days, 343 labelled station-days, 2,360 scored hours | 61 validation days in 5 folds, both stations, without 4 faulty Tannay station-days | §2.2, §4.1; `src/acras_v2/resources/splits.json`, `src/acras_v2/config.py` |
| Passages of the headline number | 2,483 core passes | 1,422 passages: 331 pistons and 1,091 turboprops | `artifacts/tables/v1/29_weeks/cv_cnn.csv`; entry 18, entry 47 |
| Days kept for the end | 4 held-out days, 73 core passes, read once: 0.808 at 0.60 FA per hour | 12 test days, 210 passages, scored once: 0.889 (entry 54) | §4.13; `src/acras_v2/resources/test_days.json`, entry 47 |

Two of these rules were measured on the 26 common days of §10.3, with the models of both approaches:

- **Hit within 10 km or within the passage:** the 10 km window finds 3 to 5 points more, and 6 to 8 points more by pure chance
  (entry 16).
- **One FA per aircraft or per alarm:** at 5 FA per station-day the first approach's CNN finds 49% of the core passes with the first count and
  65% with the second (entry 15).

### 10.2 The common rule, coded twice

 One rule was then written for both approaches:

1. alarms at most 5 s apart are joined, and those under 3 s are dropped;
2. a propeller counts when it is within 5 km and at least 5° above the horizon, and it is found when an alarm touches it, give or
   take 10 s;
3. each alarm counts once, however many aircraft it overlaps;
4. the score is the mean share of passages found at 1, 2, 5, 10 and 20 FA per station-day.

In the first package it is `src/acras_v1/research/common_rule.py`. In the second it is the rule `COMMON` of `src/acras_v2/evaluation.py`. Read line by
line, they still differ on these points:

| Point | The first approach's code | The second approach's code | Known effect |
|---|---|---|---|
| Seconds where the truth is unknown (propeller between 5 and 10 km or under 5°, unknown type, end of a track) | every alarm that touches no passage is an FA | these seconds and the 30 s around them are left out first | large: 44.6% against 56.7% for the same model (§10.3.5) |
| An alarm that finds a passage and goes on long after it | never an FA | the part that goes on more than 30 s after it, on negative seconds, is an FA | not measured |
| An aircraft that leaves the zone and comes back | one passage, from the first to the last second | several passages | not measured alone |
| A passage partly without score | left out when less than half of its seconds have one | left out only when none has one | not measured |
| A rate that no threshold respects | the highest threshold is used and the line is marked `reached = False` | no passage is found at this rate | not measured |
| Thresholds tried | 45 per fold | 301 per fold | small (§10.3.5) |
| Altitude | GNSS first | barometric first, corrected with the sea level pressure, minus the altitude of the station | The first approach's aircraft come out 68 m higher (median), 1.5° in elevation (entry 15) |

### 10.3 Results on common days with common rules

The first approach is always represented by its delivered model: the CNN trained on 29 study weeks, 48,289 weights,
`artifacts/models/v1_cnn`. §10.3.1 to §10.3.3 use the first networks of the second approach; §10.3.4 adds its final model.

#### 10.3.1 The 26 common days, under the common rule (entry 16)

- **Days:** the 26 validation days of the second approach that are more than one day away from every day used by the first approach. No model is scored on a
  day it was trained on: the second approach uses its five fold models. The days run from September 2025 to October 2026, and only one is
  in December to February.
- **Passages:** 598, on 48 station-days (52 minus the 4 faulty ones at Tannay, entry 15).
- **Models:** the second approach's `cnn` (5 Hz bands, 30 s window, 103,329 weights, one seed, no averaging, no smoothing) and
  `lightgbm_extra` (same training days, 37 hand-made features).
- **Code:** the second approach's version of the common rule, for every model, on the same seconds
  (`scripts/analysis/v2/common_rule.py`).

| Model | 1 | 2 | 5 | 10 | 20 | Score | Score, 15° or more |
|---|---|---|---|---|---|---|---|
| first approach, delivered CNN | 24% | 37% | 57% | 70% | 77% | 0.533 | 0.631 |
| second approach, `cnn` | 71% | 74% | 81% | 85% | 88% | 0.798 | 0.877 |
| second approach, `lightgbm_extra` | 52% | 59% | 69% | 76% | 82% | 0.676 | 0.750 |

Columns 1 to 20 are the share of passages found at that number of FA per station-day.

Difference between `cnn` and the first approach's CNN: **+0.265** (95% interval 0.213 to 0.314), 5 folds out of 5. With the two other seeds of
`cnn`: +0.253 and +0.259.

Where the difference is, under an earlier form of the rule (alarms joined at 5 s, no minimum length, no tolerance; entry 15):

| Passages | first CNN | `cnn` |
|---|---|---|
| 5 to 15° | 0.342 | 0.649 |
| 15 to 30° | 0.457 | 0.847 |
| 30° or more | 0.736 | 0.862 |
| 3 to 5 km, 15° or more | 0.566 | 0.720 |
| pistons, 15° or more | 0.629 | 0.704 |
| turboprops | 0.545 | 0.871 |
| Sauverny | 0.561 | 0.765 |
| Tannay | 0.478 | 0.787 |

With the same form of the rule, at 5 FA per station-day, 306 of the 598 passages are found by both models, 168 only by `cnn`, 13
only by the first CNN and 111 by neither (entry 15).

#### 10.3.2 The same 26 days, under the first approach's rules (entry 15)

441 core passes at 15° or more, a hit anywhere within 10 km, the first approach's own code for alarms, passes and matching. The passes were
built again from the second approach's flight files.

| False alarms counted | Model | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| per aircraft overlapped (count of the first approach) | first CNN | 25% | 34% | 49% | 68% | 79% |
| per aircraft overlapped | `cnn` | 71% | 81% | 88% | 91% | 95% |
| per alarm | first CNN | 30% | 44% | 65% | 78% | 85% |
| per alarm | `cnn` | 77% | 84% | 91% | 94% | 96% |

Check that the first approach's model ran as intended: at its own threshold it finds 82.1% of the core passes (362 of 441) at 0.82 FA per hour
(entry 17). The first approach's own records give 0.848 on average in cross-validation (§4.5) and 0.808 at 0.60 FA per hour on the held-out days
(§4.13).

#### 10.3.3 The same 26 days: the data or the network? (entry 26)

The network of the first approach was built again in `src/acras_v2/models/first_net.py` and trained on the second approach's data, with the second approach's labels, examples and
training. Common rule, the second approach's code, 598 passages. `cnn_base` is the `cnn` of §10.3.1 with the later folds and labels.

| Model | 1 | 2 | 5 | 10 | 20 | Score |
|---|---|---|---|---|---|---|
| first approach, delivered CNN | 24% | 37% | 57% | 70% | 77% | 0.533 |
| first network on the new data, seed 0 (`first_net`) | 49% | 64% | 75% | 81% | 86% | 0.709 |
| the same, seed 1 (`first_net_seed1`) | 56% | 64% | 76% | 83% | 88% | 0.734 |
| second approach, `cnn_base` | 68% | 74% | 80% | 84% | 88% | 0.789 |
| second approach, `cnn_base_seed1` | 67% | 74% | 81% | 85% | 88% | 0.792 |

- Same network, the second approach's data and training: +0.188 (0.142 to 0.231).
- Same data and training, the second approach's network: +0.069 (0.045 to 0.097).

So about three quarters of the difference come from the data, the labels, the preprocessing and the training together, and one quarter from the
network with its inputs. The first part holds several things at once: the number of passages, the minimum elevation of the positives (5° or 15°), the
choice of the negatives, the way the background is taken away, the bands (from 40 Hz instead of 35) and the turn of the azimuth
(`src/acras_v2/models/first_net.py`). The second holds the window (30 s instead of 20), the bands up to 800 Hz, no VLF and three direction numbers instead of maps. The test does
not separate them. Without the extra hours the new CNN loses 0.079 under the common rule (entry 3, `runs.csv`). Entry 26 gives "about 8,000 passages per fold against 2,483": the first
count starts at 5° and the second at 15°, so the ratio is only a rough one.

#### 10.3.4 The same 26 days, step by step up to the final model

Same days, same 598 passages, same seconds for every model, common rule. Where a step has two seeds, the numbers are their mean.
Table: [`steps.csv`](../artifacts/tables/v2/compare_approaches/steps.csv), figure:
[`v1_to_v2_steps_same_days.png`](figures/v1_to_v2_steps_same_days.png), script: `scripts/analysis/v2/steps_on_common_days.py`. Nothing was trained for it.

| Step | 1 | 2 | 5 | 10 | 20 | Score | Score, 15° or more | Gain over the first approach | Gain over the step before |
|---|---|---|---|---|---|---|---|---|---|
| first approach, CNN as delivered | 24% | 37% | 57% | 70% | 77% | 0.533 | 0.631 | | |
| same network, with the new data, labels, preprocessing and training (`first_net`, 2 seeds) | 52% | 64% | 76% | 82% | 87% | 0.722 | 0.796 | +0.188 (0.142 to 0.231) | +0.188 |
| new CNN, with its own inputs (`cnn_base`, 2 seeds) | 67% | 74% | 81% | 85% | 88% | 0.790 | 0.874 | +0.257 (0.206 to 0.302) | +0.069 |
| four networks at 1 Hz, 30 s mean (fixed reference, entry 31) | 77% | 83% | 87% | 90% | 92% | 0.858 | 0.926 | +0.324 (0.264 to 0.372) | +0.068 |
| **final model** (entry 47) | **83%** | **86%** | **91%** | **92%** | **94%** | **0.891** | **0.958** | **+0.358 (0.299 to 0.410)** | +0.033 |

- **Every gain over the first approach is better on 5 folds out of 5.**
- **A 30 s mean alone does not explain the end of the table:** on the CNN of the first approach it gives 0.547, +0.013 (-0.008 to +0.029).
- **It holds for higher aircraft too:** at 15° or more, the lowest elevation that the first approach was trained on, the same network goes from 0.631 to 0.796.
- **Limits:** the choices of the second approach, above all those of the last two lines, were made on 61 validation days that include these 26, so the gain is optimistic by an unknown
  amount. The intervals cover the days, not the trainings: the first approach has one delivered CNN here. The other limits are in §10.3.6 (seasons, station-days that the first approach would refuse).

#### 10.3.5 The 4 held-out days of the first approach, two codes

Days: 2025-07-02, 2025-07-19, 2025-12-16 and 2026-02-21, both stations. The first approach's two final models (CNN and gradient boosting).
**No model of the second approach was run on these days.** Passages: 77 in the first approach's labels, 80 in the second approach's.

Do the two codes agree when they count FA in the same way (every alarm outside a passage)? Nearly:

| | The first approach's code | The second approach's code |
|---|---|---|
| CNN at its own threshold: passages found | 75% | 75.9% |
| CNN at its own threshold: FA per station-day | 10.7 | 10.4 |
| CNN, score | 41.8% | 44.6% |
| Gradient boosting, score | 26.2% | 25.8% |

How much the doubtful seconds change the score of the same CNN, with the second approach's code:

| Way to count | 1 | 2 | 5 | 10 | 20 | Score |
|---|---|---|---|---|---|---|
| every alarm outside a passage (the first approach's code) | 8 | 13 | 47 | 73 | 82 | 44.6% |
| doubtful seconds left out (the second approach's code) | 13 | 42 | 68 | 77 | 84 | 56.7% |

The output table of the first code is not in the repository; its numbers are kept in `scripts/analysis/v2/first_heldout.py`.
The rest of the gap between the two codes comes from the labels (altitude, below) and from the thresholds tried.

#### 10.3.6 Limits of these comparisons

- **The choices were made on these days.** The second approach's settings were chosen on validation days that include the 26 common days (entry 15).
  This favours the second approach's models by an unknown amount.
- **The seasons.** The second approach's training holds many days around the 26 days, with a gap of one day. The first approach's study weeks cover few of
  these months (entry 15).
- **Sound that the first approach's checks would refuse.** The first approach's quality check would leave out 16 of the 52 station-days, all at Tannay, 4 of
  which the second approach leaves out too. Without them the difference is +0.226 (0.187 to 0.290) instead of +0.270, alarms joined at 5 s
  (entry 15).
- **Thresholds on the scored days,** for every model of §10.3, except where "its own threshold" is written (entry 17).
- **One code did the work.** §10.3.1 to §10.3.4 were run with the code, the stored sound and the labels of the second approach. Their detailed outputs stay
  out of git (`data/v2/derived/compare_approaches/`).
- **Two different 0.533.** The first approach's CNN gets 0.533 under the common rule (entry 16). It also gets 0.533 after a 30 s mean, under an
  earlier form of the rule (entry 15). These are two measures.
- **Older labels.** §10.3.1 and §10.3.2 were computed before the holes in the flight data were left out (R88). Run again on the labels of today, their scores move by 0.003 at most, and by
  0.01 in the smallest groups. §10.3.3 and §10.3.4 use the labels of today.
- **Other scores of the same runs.** `artifacts/tables/v2/runs.csv` gives `cnn` 0.811 and `cnn_base` 0.819. Those are on all the
  validation days of the second approach (44 and 61), not on the 26 common ones.

### 10.4 What is still different or undecided

- **Aircraft between 5 and 10 km.** This is the main open point. In their own rules, both sides refuse to count such an alarm as
  false: `hit_at_range` in the first approach, don't-care in the second. In the common rule the first approach's code counts it as false and the second approach's does not.
  - For leaving it out: at 5 FA per station-day, 46% of what the first way calls an FA happens while a doubtful aircraft is there,
    and a detector that hears a propeller at 7 km is right.
  - Against: alarms in this ring then cost nothing. In entry 32 a change that uses the other station gains +0.035 for this reason only,
    and gives -0.005 (-0.012 to +0.003) once the ring counts.
  - State: not settled. `common_rule.py` counts these alarms, `evaluation.COMMON` leaves these seconds out. Until both use the same way, scores
    from the two codes must not be put side by side. All the numbers of §10.3.1 to §10.3.4 come from one code, so they can.
- **Beyond 8.1 km** on one side of each station, the flight data has no aircraft at all (`README.md#terms`, "Far radius"). No
  rule repairs that.
- **Minimum elevation.** The common rule takes 5°. The score at 15° or more is given next to it (entry 16). Each side keeps its own
  headline number.
- **Passages that rest on one position or none.** 17 of the second approach's 1,422 passages. The second approach proposes to count a passage only when at least two
  positions were received during it. Nothing is changed for now (entry 48).
- **Altitude.** Each side still has its own in the code, and the second approach keeps the corrected barometric one (`report/5_decisions.md`).

### 10.5 What is not known

- **The final models on more common days.** §10.3.4 has 26 days. No training is needed for more: 43 of the second approach's 61 validation days are more than one day away from the first approach's days (counted
  for this document from `src/acras_v2/resources/splits.json` and `src/acras_v1/config.py`). They are these 26 days and 17 days from
  November 2025 to February 2026.
- **The second approach's models on the 4 held-out days of the first approach.** Possible since the final model is frozen, and not done. No result in the
  repository. On these days the 0.910 model would answer with its five folds together, a form that was never scored
  (`src/acras_v2/final_model.py`).
- **The models of the first approach on the 12 test days.** Six of these days are inside its study weeks (2025-08-16, 08-27, 10-13, 11-10, 11-29 and 2026-01-08), so its models can only be scored on the
  six others. The final model was scored on all twelve (entry 54).
- **The first approach's research runs under the common rule.** The code can do it (`--runs x0_hgb,x0_cnn`). No result table is in
  `artifacts/`.
- **How much each rule of §10.1 moves a score on its own,** beyond the two measured there.
- **Whose probabilities are better calibrated.** Both sides calibrate, and no common check is recorded.

### 10.6 Same step, two versions

Paths start at `src/acras_v1/` for the first approach and `src/acras_v2/` for the second approach, unless they are written in full. The differences were
read in the code; numbers that come from a record say so.

| Step | First approach | Second approach | Main difference |
|---|---|---|---|
| API client | `api.py` | `api.py` | First: one request at a time, waits as long as the server asks. Second: at least 1.1 s between requests, shared by all the processes, and every reply kept as received |
| Download | `download.py`, `flights.py`, `meteo.py` | `download.py`, `extra.py`, `ordinary.py` | First: stretches of sound around passes, some jets and helicopters, and quiet moments, plus whole validation and held-out days. Second: whole days, then whole hours with a propeller or a helicopter |
| Aircraft types | `aircraft_types.py`, `resources/icao_types.csv` | `aircraft_types.py` | First: ICAO table in the repository, then the ADS-B category for helicopters; ultralights are propellers. Second: ICAO table downloaded, then the OpenSky database by address |
| Flights and labels | `flights.py`, `geometry.py`, `labels.py` | `labels.py`, `build.py`, `days.py` | First: four labels; a propeller second needs 15°, no other aircraft in its zone and an audible pass. Second: three labels; 5° is enough, also with a jet nearby |
| Sound delay | `calibrate.py` | none | The first approach fits an offset per station. The second approach uses the travel time alone |
| Can it be heard? | `calibrate.py` | `research/audibility.py`, `research/signs.py` | The first approach removes passes judged inaudible from training. The second approach tried something close and kept them: without them the score fell by 0.010 (entry 20) |
| Background removal | `background.py` | `compact.py` | Same idea: median of the past 10 min for each frequency. First: every 10 s, on bands of 5 Hz, from 60 s of history. Second: every minute, on bins of 1 Hz, from 5 min of history |
| Inputs | `dataset.py` | `packs.py`, `wide.py`, `tonal.py`, `frames.py` | First: 20 s, 35 to 650 Hz in 5 Hz bands, 0 to 40 Hz, full direction maps. Second: 30 s or a long sequence, 40 to 800 Hz in 5 Hz, 1 Hz or logarithmic bands, three direction numbers or full maps. Both hide the true azimuth |
| Quality checks | `quality.py` | `extra_build.py`, `config.py` (`EXCLUDED_STATION_DAYS`), `frames.py` | First: whole station-days, night level from 400 to 800 Hz above -95 dB. Second: hour by hour for the extra hours, same band above -87 dB or a silent microphone, and a short list of faulty days |
| Training examples | `dataset.py` | `models/training.py`, `models/augment.py` | First: up to 5 quiet and 2 jet or helicopter windows per propeller window, drawn once, with time-reversed copies. Second: 3 negatives per positive, drawn again at each pass, later mixed and weakened |
| Hard negatives | `models/hardneg.py` | `models/training.py` (`worst_flags`), `models/tcn.py` (`mine`) | Both tried to train on the false alarms of a first model, and neither kept it (§4.12, entry 35) |
| Hand-made features | `models/features.py` | `models/features.py` | 20 features against 37. The second approach adds narrow lines and harmonics |
| Baseline | `models/baseline.py` | `models/simple_models.py` | Gradient boosting on both sides: scikit-learn with early stopping, or LightGBM with 400 trees. The second approach also has a constant, one line and a logistic regression |
| CNN | `models/cnn.py` | `models/cnn.py` | First: two branches averaged over time and frequency, 48,289 weights, stops early on validation windows. Second: keeps the position in frequency, fixed number of passes |
| Sequence model | `models/crnn.py` | `models/tcn.py` | First: a recurrent network inside the 20 s window, not adopted (§4.8). Second: past-only convolutions that see 135 s (entry 25), part of the 0.910 model |
| Calibration | `models/platt.py` | `models/calibration.py` | Platt scaling on both sides. The first approach fits it on the threshold days, for `predict` only. The second approach scores it with the Brier score, each fold corrected by the others |
| Evaluation | `evaluate.py`, `report.py`, `research/curves.py` | `evaluation.py`, `research/runs.py`, `research/errors.py` | §10.1 |
| Comparing two models | `research/paired.py`, `research/stage0.py` | `research/runs.py` (`compare`) | First: draws of weeks then flights, a screen on validation days, one final check on test folds. Second: draws of days, keep rule on validation days only |
| Common rule | `research/common_rule.py` | `evaluation.py` (`COMMON`), `scripts/analysis/v2/common_rule.py` | §10.2 |
| Using the final model | `detector.py` (`predict`), `artifacts/models/v1_cnn` | `final_model.py` (`acras-v2 detect`), `artifacts/models/v2_final_model` | First: one network with its threshold and its calibration. Second: four runs of five networks each, one per fold, with the thresholds of each fold and the calibration of the average in `artifacts/tables/v2/test_days/final_model.json`, which `detect` does not apply |
| Settings | `config.py` | `config.py`, `src/acras_v2/resources/runs/*.toml`, `src/acras_v2/resources/splits.json` | First: one file for everything. Second: one file per run |
| Command line | `acras-v1` (`cli.py`) | `acras-v2` (`cli.py`) | One command per step on both sides. The first approach's data is in `data/` (`ACRAS_DATA_DIR`), the second approach's in `data/v2/` (`ACRAS_V2_DATA_DIR`) |

### 10.7 Two words for the same thing

From the section [Terms](../README.md#terms) of the root `README.md`. Three words mean different things on the two sides; they come first.

| First approach | Second approach | Careful |
|---|---|---|
| score: the output of the model at one second | score: the mean share of passages found at five FA rates. The output at one second is a **detection** or a probability | same word, two meanings |
| test folds: part of the cross-validation | test days: the 12 days closed until the end | The first approach's **held-out days** are what the second approach calls test days |
| val days: the days that choose the threshold | validation days: the days that are scored, and that also choose the thresholds | same word, two roles |
| core pass | passage | 15° against 5°, see §10.1 |
| `recall_core` | share of passages detected | |
| event, alarm | alarm | |
| `false_alarm` + `wrong_type` | false alarm | counted per aircraft or per alarm |
| `hit_at_range` | alarm on don't-care frames | neither a hit nor an FA |
| `untracked` | no separate word | an FA for the second approach |
| false alarms per hour, per day | false alarms per station-day | 1 per hour is 24 per station-day |
| PROP | positive frame | |
| NONE, OTHER (jet or helicopter) | negative frame | |
| UNSURE | don't-care frame | |
| hum | background | |
| noise map (usual directions of the background) | no equivalent | |
| slot (a stretch of sound) | hour, extra hour | |
| HGB | LightGBM | two libraries for gradient boosting |
| W-screen, W-final | keep rule | |
| arm (x22a, ...) | run, experiment | |
| ruling (R45, R54, ...) | ruling (R59 to R92) | same file |

---

# Part 2. Second approach

Package [`acras_v2`](../src/acras_v2/). It was developed in a separate repository before it came here: the commit numbers of this part and
of `runs.csv` are those of that repository. At those commits the package is called `acras_detector`, the run files are in `configs/`, the tables in `results/`, the scripts in `exploration/`, and
`first_net` has another name. One entry per experiment: the question, what was done, the result, how it is read, the decision.

- **One line per run** is in [`runs.csv`](../artifacts/tables/v2/runs.csv), written by the run itself; one line per experiment in
  [`experiments.csv`](../artifacts/tables/v2/experiments.csv). The settings are in `src/acras_v2/resources/runs/<name>.toml`, the detections and counts in
  `data/v2/runs/` (not in git).
- **Each entry says what was true when it was written,** and a later one can change it.
- **"New" and "our"** mean the second approach in these entries.
- **A bare file name** such as `signs.py` is a module of `src/acras_v2/` (at its root, in `models/` or in `research/`), or a script of
  `scripts/analysis/v2/`.

## 11. Second approach: all the experiments

Scores go from 0 to 1. The score is the mean share of passages found at 1, 2, 5, 10 and 20 false alarms per station-day. Intervals are 95%.
"Folds" is the number of folds that get better, out of 5. Three things to know before using these numbers:

- **Entries 1 to 13 use the first alarm rule**, where each run of consecutive seconds is an alarm. Entries 14 to 17 compare several
  rules. The common rule is used from entry 18 on. Scores under two rules are not comparable. `runs.csv` has every run scored
  again with the common rule; the table as it was before is
  [`runs_old_alarm_rule.csv`](../artifacts/tables/v2/runs_old_alarm_rule.csv).
- **The scored days change:** 44 validation days until entry 17, 61 from entry 18 on.
- **The same run can differ by 0.002 to 0.003** between an entry and `runs.csv`: every run was scored again, when the
  holes in the flight data were left out (R88).

| Entry | Question | Verdict |
|---|---|---|
| 1 | How far do simple models get? | LightGBM is the baseline to beat: 0.641 |
| 1a | Is it real? | No sign of leakage: 0.002 with shifted alarms, 0.010 with shuffled labels |
| 1b | How noisy is a run? | Seeds spread by 0.008: a change must gain more than about 0.01 |
| 1c | What do the direction features add? | No clear effect on the score (-0.008 without them). They stay |
| 1d | Does the gap around validation days matter? | Nothing measurable, weak test. The gap stays |
| 1e | Does averaging the output over time help? | Yes, but not adopted then. See entries 14 and 47 |
| 1f | Is the probability honest? | Not as it comes out. Platt scaling adopted |
| 2 | Does a basic CNN beat the simple models? | Yes: 0.740, +0.095 over LightGBM, 5 folds. New reference |
| 3 | Do the extra passages help? | The CNN a lot (-0.105 without them), LightGBM not at all. They stay |
| 5 | Does keeping the position in frequency help? | Averaging it away loses 0.012, not proven here, proven under the common rule (entry 18). It is kept |
| 6 | What does direction add? | Nothing for the CNN. LightGBM loses 0.030 without it |
| 7 | Which window: 10, 30 or 60 s? | 30 s stays |
| 11 | Are the size and the learning rate right? | Nothing better found |
| 12 | What makes the false alarms of the CNN? | 60% have no tracked aircraft within 10 km. Many alarms are pieces of one event |
| 13 | Where does the CNN lose passages? | Low, short, far, and piston aircraft. The score keeps every passage |
| 14 | How to group seconds into alarms? Does smoothing help? | Alarms at most 5 s apart are joined. A 30 s mean gains 0.035, left for the final model |
| 15 | The first approach's model and the second approach's on the same days | The second approach's CNN is ahead on the 26 common days, under both sets of rules. See §10.3 |
| 16 | When does an alarm detect a passage? | When it touches the passage, give or take 10 s. Now part of the common rule |
| 17 | Are the results honest? What is in the faint passages? | No leakage found. 40% of the passages without any visible sign are still found |
| 18 | New references with the winter days | CNN 0.811 to 0.817, LightGBM 0.721. Pistons are 23% of the passages and 60% of the misses |
| 19 | Do the passages of summer 2025 help? | Not kept: +0.005, not proven |
| 20 | Does leaving out the passages without visible sign help? | Not kept: -0.010 |
| 21 | Does weighing pistons 3 times more help? | Not kept: -0.026 |
| 22 | Do the very low frequencies help the CNN? | Not kept: +0.005, not proven |
| 23 | Do full direction maps help? | Not kept: +0.009, but 3 folds only. See entry 44 |
| 24 | Does a 60 s window help? | Not kept. It showed a flaw of the network, repaired in entry 27 |
| 25 | Does a network that reads a sequence beat the 30 s window? | Level with the CNN: -0.005. Not kept as it was |
| 26 | Where does the lead over the first approach come from? | About three quarters from the data, labels and training, one quarter from the network |
| 27 | Does a steadier training help? | Averaged weights kept for the sequence network: +0.017, 5 folds. `tcn_average` is the new base |
| 28 | Does a second stage that judges the first one help? | Not kept. A 30 s mean does as well or better |
| 29 | Do 1 Hz bins help the CNN? | Yes: +0.011, 4 folds. The very low frequencies add nothing on top |
| 30 | What improves `tcn_average`? | Nothing kept, out of eight changes |
| 31 | What would averaging the best models give? | 0.877 with four networks and a 30 s mean. Fixed as the reference  |
| 32 | Two stations that listen together | Not kept: the gain of 0.035 vanishes when the 5 to 10 km ring counts |
| 33 | Eight settings of the sequence network | None is better |
| 34 | Harder training examples | Kept, with a long training (entry 46) |
| 35 | Learning from its own false alarms | Not kept: -0.017 |
| 36 | Side tasks: the other aircraft and the distance | Not in the recipe: +0.005, then nothing on top of entry 38 |
| 37 | Should the clearest seconds of a passage count more? | Kept for both networks: +0.017 and +0.018 |
| 38 | Inputs that bring out the lines of an engine | Logarithmic frequencies kept for both networks: +0.012 and +0.013. Lines, harmonics and finer bands add nothing |
| 39 | Other memories: GRU, attention | Not kept |
| 40 | A threshold that follows the last hour | Not kept: every setting loses |
| 41 | The eight microphones, taken apart | Not pursued: the faint pistons do not come out |
| 42 | Do ordinary hours lower the false alarms? | Not kept: +0.003, not proven |
| 43 | What are the false alarms that are left? | Jets are not the cause. At 5 per station-day, 27 to 29% are probably aircraft that the flight data does not know. The score does not change |
| 44 | Direction maps, again | Kept for the window CNN (+0.022), not for the larger sequence network |
| 45 | What does an answer 30 s later give? | +0.009 to +0.015. Not taken: the final model answers at once |
| 46 | The recipe, trained longer | Kept: 64 passes, and twice the filters for the sequence network |
| 47 | The final model | **0.910** against 0.877 for the reference: +0.032 (0.026 to 0.041), 5 folds. 85.7% of the passages at 1 false alarm per station-day |
| 48 | Are the short passages real? | Most are. 17 of 1,422 rest on one position or none. A cleaner rule is proposed, nothing is changed |
| 49 | Are some false alarms aircraft with a broken track? | At most a few in a hundred. The rule stays |
| 50 | Does the window CNN gain from twice the filters, with the new recipe? | Not kept: +0.003, not proven |
| 51 | Direction maps that are hidden half of the time | Not kept: +0.002, not proven. Hiding them cures the learning by heart |
| 52 | A CRNN with the new recipe | Not kept: -0.013 after the 30 s mean |
| 53 | The larger sequence network, 128 passes | Not kept: -0.008. 64 passes are enough |
| 54 | **The test days, once** | **0.889** (0.812 to 0.939) on 12 whole days, against 0.910 on validation. The model rings 1.3 to 1.6 times more often than aimed at |

- **Numbers 4, 8, 9 and 10 have no entry.** They were [planned](2_what_worked_what_failed.md#experiments-planned-before-the-loop). The
  same questions were answered later: 4 (1 Hz) in entry 29, 8 (its own false alarms) in entry 35, 9 (mixed noise) in entry 34 and
  10 (logarithmic frequencies) in entry 38.
- **The 0.910 model** is the mean of `tcn_big64`, `tcn_big64_seed1`, `cnn_recipe64_maps` and `cnn_recipe64_maps_seed1`, then a 30 s mean.
  It is an average of runs, so it has no line of its own in `runs.csv`.
- **The 12 test days** were scored once, in entry 54. Every other score is a validation score.

## Rules common to every run

**Common to every run, unless the entry says otherwise.** 60 days labelled with the 5 km and 5° rule; 12 test days
never used; 44 validation days split into 5 folds of whole days, both stations together; the days next to a validation
day are left out of that fold's training. In each fold the sampler draws, once, a random fifth of the positive seconds
and three times as many negatives (25% loud, 25% with a jet or helicopter within 5 km, 50% random), seed = run seed ×
100 + fold. The model gives a probability to every second of the fold's validation days. Each fold chooses its own
thresholds on its own validation days. Score: mean share of passages detected at 1, 2, 5, 10 and 20 false alarms per
station-day heard. Difference between two runs: the same 2,000 random draws of validation days (within each fold, a
day brings both stations, thresholds chosen again in each draw) give a 95% interval. Rule to keep a change: gain above
our noise and better on at least 4 of the 5 folds. All numbers below are after the rescore (false alarms
per day heard), unless marked.

**From experiment 2 on, unless the run says `extra = false`:** the extra hours are in training too: 6,844
hours on 401 days (every downloaded hour with a propeller or a helicopter within 5 km, minus hours without sound and 53
faulty Tannay hours; the first approach's held-out days and their neighbours left out; days next to a test or validation day
left out by the same gap rule). About 580,000 training seconds per fold instead of 58,000. The CNN draws a new fifth of
the positive seconds at each of its passes. A run that scores slightly different seconds than its parent (another window
length) is compared with it on the seconds both scored (`simple_models.on_common_seconds`). Curves:
`artifacts/figures/v2/detection_curves_cnn.png`.

**From experiment 18 on:** the common alarm rule (`evaluation.COMMON`: alarms at most 5 s apart joined, those
under 3 s dropped, each counted once; an alarm detects a passage when it touches it, with 10 s of tolerance) and 61
validation days (`src/acras_v2/resources/splits.json`: the 44 earlier days and 17 winter days). A change is kept if the 95% interval of its
gain is above zero, at least 4 of the 5 folds improve and no station loses more than 0.03; under a gain of 0.02 a second seed
decides. Every line of `artifacts/tables/v2/runs.csv` was scored again with this alarm rule; the column `split` says on which days
(`44days` or `61days`), and runs of different splits are never compared. The numbers in the entries 1 to 13 below are under
the old rule; the table as it was is in `artifacts/tables/v2/runs_old_alarm_rule.csv`.

# Second approach, first round: simple models, first networks, rules

## Entry 1. How far do simple models get?

- **Done:** 37 hand-made features per second from the last 30 s (`features.py`), then four models trained on the same
  rows: a constant, the strongest line alone, logistic regression (features standardized on the fold's training rows),
  LightGBM (400 trees, learning rate 0.05, 31 leaves, at least 200 seconds per leaf, 80% of rows and 80% of features per
  tree; not tuned). Runs `constant`, `line`, `logistic`, `lightgbm`, each the parent of the next.
- **Result:** 0.000, 0.038, 0.246, **0.641**. LightGBM detects 66% of the passages at 5 false alarms per station-day;
  gain over logistic regression +0.395 (0.343 to 0.439), better on 5/5 folds.
- **Decision:** LightGBM is the baseline the CNN has to beat.

## Entry 1a. Is it real? (controls)

- **Done:** the LightGBM detections shifted by one hour against the labels; LightGBM trained on shuffled labels.
- **Result:** 0.002 and 0.010, against 0.647 for the real run (before the rescore). Training and validation days are at
  least 2 days apart in every fold.
- **Decision:** no sign of leakage.

## Entry 1b. How noisy is a run? (seeds)

- **Done:** `lightgbm_seed1` and `lightgbm_seed2`, identical to `lightgbm` except the seed. A seed changes the training
  seconds drawn by the sampler and the random choices of the trees.
- **Result:** 0.641, 0.635, 0.643: spread 0.008. A single fold moves by up to 0.04.
- **Decision:** a change must gain more than about 0.01, and one fold alone decides nothing.

## Entry 1c. What do the direction features add? (ablation)

- **Done:** `lightgbm_no_direction`, a copy of `lightgbm` with the 7 direction features removed (config key `without`):
  elevation, its spread and change, azimuth speed and irregularity, peak strength and contrast. Same seed, so the
  sampler draws exactly the same training seconds; only the columns differ (the trees still draw 80% of the remaining
  columns, so their random choices differ too). Scored like every run, then compared with `lightgbm` on the same draws of
  days. Recall at 5 false alarms per day was also read per station.
- **Result:** 0.634, difference -0.008 (-0.031 to +0.008), better on 2/5 folds: no clear effect on the score. But the
  stations disagree: Sauverny 68% → 59%, Tannay 64% → 68%, more than between seeds. Both stations share one threshold
  per fold, so part of it can be false alarms moving from one station to the other. One seed only.
- **Decision:** the direction features stay. To check again with the extra hours and more than one seed.

## Entry 1d. Does the gap around validation days matter?

- **Done:** `lightgbm_no_val_gap` keeps the days next to validation days in training; `lightgbm_no_val_gap_same_size`
  keeps them but drops as many other days, so that only closeness changes.
- **Result:** +0.001 (-0.013 to +0.011), 2/5 folds; +0.003 (-0.014 to +0.018), 2/5 folds. Only 11 neighbouring days
  over the five folds, so the test is weak.
- **Decision:** keep the gap; run the test again with the extra hours.

## Entry 1e. Averaging the detections over time (no training, before the rescore, not adopted)

- **Done:** the LightGBM log-odds averaged over the last 3 to 30 s, past only.
- **Result:** 0.647 → 0.671 (3 s), 0.692 (5 s), 0.700 (10 s), 0.713 (30 s); 5/5 folds for each length. Part of the gain
  is how false alarms are counted (flickers merge), and it delays the alarm.
- **Decision:** left open then; see entries 14 and 47.

## Entry 1f. Is the probability honest? (calibration, no training)

- **Done:** on the out-of-fold detections, Platt scaling and isotonic regression, each fold calibrated on the other four.
- **Result:** raw LightGBM Brier 0.036 (worse than the constant, 0.015); calibrated 0.0096 with both methods. Every run
  now records its calibrated Brier score and skill.
- **Reading:** a model learns the share of positives that it is shown. Training shows 25%, a real day has 1.5%. In log-odds this is a constant
  shift of log(0.015/0.985) - log(0.25/0.75), about -3.1, close to the -2.9 that Platt scaling finds. Isotonic regression is
  an increasing staircase: it needs more data and gives the same value to many seconds.
- **Decision:** the output is a calibrated probability, Platt scaling (R81).

## Entry 1, details

First alarm rule, 44 validation days, 1,130 passages. FA: false alarms per station-day. The controls (entry 1a), the error analysis and the smoothing table were computed
before the rescore, when false alarms were not yet divided by the share of the day that was heard: they give 0.647 for LightGBM where the rescored value is 0.641, and move by 1 to 2
points at most.

| Model | Score | 1 FA/day | 2 | 5 | 10 | 20 | Folds better than the model above |
|---|---|---|---|---|---|---|---|
| Constant | 0.000 | 0% | 0% | 0% | 0% | 0% | |
| Strongest line only | 0.038 | 0% | 1% | 3% | 5% | 9% | 5/5 |
| Logistic regression | 0.246 | 12% | 16% | 24% | 31% | 40% | 5/5 |
| **LightGBM** | **0.641** | **50%** | **56%** | **66%** | **71%** | **77%** | 5/5 |


![Detection curves](../artifacts/figures/v2/detection_curves.png)

### What the models do

Every second gets 37 numbers computed from the last 30 seconds only (full list with the reason for each: `report/4_data_and_preprocessing.md`):

| Group | What it measures | Why |
|---|---|---|
| Loudness (16) | level of 7 frequency bands above the past background, how it changes, how it is spread | a passage rises and falls |
| Lines (11) | strength, frequency, number and slope of the narrow lines | a propeller makes lines at its blade rate; they slide down as it passes (Doppler) |
| Harmonics (3) | strength of a series f, 2f, 3f | the signature of a propeller |
| Direction (7) | elevation, how fast the azimuth turns, how sharp the direction is | an aircraft moves across the sky, a road does not |

- **Constant:** always the same probability. It must detect nothing, and it does, so the chain works.
- **Strongest line:** one feature. It fails, probably because jets, trains and machines also make lines.
- **Logistic regression:** a weighted sum of the features. Each feature can only push the probability up or down.
- **LightGBM:** 400 small decision trees, each correcting the previous ones. It can learn "a strong line **and** a falling
  frequency **and** not too broad". The jump from 0.25 to 0.65 says that a weighted sum is too simple for these features.

Most used by LightGBM (share of the total gain): mean line strength 32%, slope of the line frequency 10%, maximum line
strength 6%, line frequency 5%. The share only says what the trees use; correlated features split it between them.

### What LightGBM gets wrong (at 5 false alarms per station-day)

**Missed passages**

| Share detected | Sauverny | Tannay |
|---|---|---|
| Turboprops | 79% (262 passages) | 72% (576) |
| Pistons | 52% (176) | **29%** (116) |
| Elevation below 10° | **20%** (69) | **6%** (63) |
| Closest distance 4 to 5 km | 69% (189) | **30%** (109) |
| Aircraft seen in training | 71% (312) | 68% (575) |
| New aircraft | 60% (126) | 50% (117) |

- **Pistons are the weak point**, above all at Tannay. The extra download starts with them.
- **Passages below 10° are almost never found at Tannay.** The label rule keeps everything above 5°.
- **Close misses are mostly heard.** At Sauverny, 30 of the 80 passages closer than 2 km are missed, but for 26 of them the
  probability reached 0.92 or more. The thresholds are even higher (0.976 to 0.986), because some negatives get there too.
- The gap between seen and new aircraft may come from the mix of aircraft types; the two effects were not separated.

**False alarms** (391 in total)

- **82% last 2 seconds or less.** They are flickers, where a real passage lasts about a minute.
- **75% have no jet and no helicopter within 5 km.** Their source is unknown: vehicles, trains, machines, or light aircraft
  that do not send their position. Someone has to look at a sample.

### Averaging the detections over time (exploratory, not adopted)

Because most false alarms are flickers, the log-odds were averaged over the last seconds, past only, with no new training:

| Average over | 1 s (now) | 3 s | 5 s | 10 s | 20 s | 30 s |
|---|---|---|---|---|---|---|
| Score | 0.647 | 0.671 | 0.692 | 0.700 | 0.710 | 0.713 |

Every length is better on 5 of 5 folds. Part of the gain comes from how we count: ten flickers become one alarm or none.
It also delays the alarm, and our 30 s tolerance after a passage hides part of that delay. **10 s** gives most of the gain.

### Is the probability honest? (calibration)

The output is read by a person next to the jet and helicopter probabilities, so a 0.7 must mean a propeller about 70% of
the time. Raw LightGBM does not: trained on 25% positives, it sees 1.5% on whole days. When it says 0.5 to 0.7 a
propeller is there 6% of the time, 0.7 to 0.9: 19%. Platt scaling (a logistic regression on the log-odds of the raw
output, fitted on the other four folds) corrects it; its shift for LightGBM is -2.9 and its slope 1.07, so it mostly
undoes the training ratio.

Brier score: mean of (probability - truth)^2, lower is better. Skill: 1 - Brier / Brier of the constant share of
positive seconds (0: no better than the constant, 1: perfect).

| Run | Score | Brier, calibrated | Skill |
|---|---|---|---|
| constant | 0.000 | 0.0148 | 0.00 |
| one line | 0.038 | 0.0145 | 0.02 |
| logistic | 0.246 | 0.0128 | 0.14 |
| LightGBM (3 seeds) | 0.635 to 0.643 | 0.0096 | 0.35 |
| LightGBM without direction | 0.634 | 0.0100 | 0.32 |

Without calibration LightGBM's Brier is 0.036, worse than the constant. The two scores rank the models the same way.
Isotonic regression gives the same Brier as Platt; Platt was chosen (R81).

### How the first networks were trained

- **Extra hours built** in 28 min (6 processes): 7,368 hours downloaded, 6,844 kept on 768 station-days; 471 hours
  without sound; 53 Tannay hours dropped by the fault check (45 from 2026-04-04 to 04-16); no error.
- **CNN on Kuma** (a 24 GB slice of an H100, partition `mig24gb`): the whole 5 Hz dataset (32.1 M seconds) sits on the
  GPU; one pass over 592,000 windows takes 26 s, a run of 5 folds 19 min. A batch is built by indexing on the GPU, without a data loader. Eleven runs.
- **`cnn_window60` ran out of GPU memory** on its first try, when scoring 8,192 windows of 60 s at once (4.5 GB of
  activations). The scoring batch now shrinks with the window; it does not change any result.

## Entry 2. Does a basic CNN on 5 Hz bands beat the simple models, and how noisy is it?

- **Done:** `cnn`, the network of R83 (4 convolution blocks, 16 to 64 channels, flattened, dense layer
  of 64 with the 3 direction series; 103,329 weights), trained 8 passes with Adam 0.001 on the 5 Hz bands, extra hours
  in training. Parent: `lightgbm_extra` (the same training days). Then `cnn_seed1` and `cnn_seed2`, identical but for
  the seed (draws of training seconds, initial weights, order of batches). 19 min per run on Kuma.
- **Result:** **0.740**, +0.095 over LightGBM with the same data (0.072 to 0.129), better on 5/5 folds. Recall at 1, 2,
  5, 10 and 20 false alarms per station-day: 61%, 68%, 77%, 81%, 85% (LightGBM: 53%, 57%, 65%, 71%, 77%). Sauverny 74%,
  Tannay 78% at 5 false alarms; turboprops 87%, pistons 47% (LightGBM 40%). Brier 0.0071 (skill 0.52, LightGBM 0.37),
  average precision 0.69 (0.55). Seeds: 0.740, 0.740, 0.744: spread 0.004, smaller than LightGBM's (0.008); a single
  fold moves by up to 0.055, and piston recall from 42% to 47%.
- **Number of passes:** it is fixed, because stopping early would choose with the validation days. The training loss falls from 0.32 to 0.14 over the
  8 passes and says nothing about new days.
- **Decision:** the CNN is the better family (gain far above the noise, 5/5 folds).
  Noise to beat for a CNN change: about 0.005.

## Entry 3. Do the extra passages help?

- **Done:** the same models with and without the extra hours: `cnn_no_extra` against `cnn`, and `lightgbm_extra`
  against `lightgbm`. Nothing else changes (same seeds, same validation days).
- **Result:** for the CNN, +0.105 (`cnn_no_extra` is 0.635: -0.105, -0.151 to -0.076, worse on 5/5 folds). Without the
  extra hours the CNN is no better than LightGBM (0.635 against 0.641), and worse at 1 false alarm per station-day
  (40% against 50%, see the curves). For LightGBM, +0.003 (-0.013 to +0.013), 3/5 folds: nothing, although it got ten
  times more training seconds (Brier 0.0096 → 0.0093).
- **Reading:** LightGBM is limited by its 37 features, the CNN by the amount of data. More data would probably help the
  CNN again: the 1,333 passages of June to early August 2025 (R83) are an option.
- **Decision:** the extra hours stay in training for every run.

## Entry 5. Does keeping the position in frequency help?

- **Done:** `cnn_freq_mean`: after the convolutions, the feature map is averaged over frequency instead of flattened
  (70,561 weights). Parent `cnn`.
- **Why it could matter:** after the 4 blocks, one cell of the map covers the whole 30 s and about 80 Hz. Flattened, the network knows where in
  frequency a pattern sits; averaged, a line at 100 Hz and a line at 600 Hz look the same.
- **Result:** 0.727, -0.012 (-0.037 to +0.003), better on 2/5 folds.
- **Decision:** the position in frequency is kept.

## Entry 6. What does direction add?

- **Done:** `cnn_no_direction` (the 3 direction series left out, parent `cnn`) and `lightgbm_extra_no_direction` (the
  7 direction features left out, parent `lightgbm_extra`, as in 1c). Recall at 5 false alarms read per station.
- **Result:** CNN: 0.741, +0.002 (-0.021 to +0.016), 2/5 folds; Sauverny 74% → 75%, Tannay 78% → 78%: no effect.
  LightGBM: 0.614, -0.030 (-0.048 to -0.009), worse on 5/5 folds; Sauverny 66% → 58%, Tannay 64% → 65%. With ten times
  more data, the LightGBM result of 1c becomes clear: direction helps LightGBM, at Sauverny only.
- **Reading:** the CNN may find in the spectrogram what direction tells LightGBM, or our 3 series may be too crude for
  it. One seed each.
- **Decision:** nothing to keep for the CNN; the LightGBM direction features stay.

## Entry 7. Which window?

- **Done:** `cnn_window10` and `cnn_window60`, the CNN with 10 s and 60 s of input (the time pooling stops when the
  image is 1 s long). Both compared with `cnn` on the seconds both scored (a 10 s window scores about 0.3% more seconds
  after gaps, a 60 s one about 0.4% fewer).
- **Result:** 10 s: 0.750, +0.011 (-0.014 to +0.027), better on 3/5 folds, 7 min; but its Brier (0.0086) and average
  precision (0.59) are clearly worse than with 30 s (0.0071, 0.69). 60 s: 0.641, -0.098 (-0.142 to -0.025), 1/5 folds,
  37 min: recall at 5 to 20 false alarms is close to 30 s (76%, 80%, 84% against 77%, 81%, 85%) and its average
  precision is the best (0.72), but on folds 1 and 2 it detects nothing at 1 and 2 false alarms per day: there, more
  than one false alarm per station-day is more confident than any passage. Checked: no probability is rounded to 1.
- **Reading:** the low end of the curve rests on a few very confident false alarms, and it moves a lot. Which events
  they are has not been looked at (`cli errors`).
- **Decision:** 30 s stays; neither change is better on 4 of 5 folds.

## Entry 11. Are model size and learning rate right? (CNN only)

- **Done:** one change each against `cnn`: `cnn_wide` (channels 32, 64, 128, 128; 320,577 weights), `cnn_epochs16`
  (16 passes), `cnn_lr_low` (learning rate 0.0003).
- **Result:** wide: 0.721, -0.019 (-0.054 to +0.018), 3/5 folds; like the 60 s window, it detects nothing at 1 false
  alarm per day on one fold. 16 passes: 0.755, +0.015 (-0.008 to +0.028), but better on 2/5 folds only; 37 min.
  Learning rate 0.0003: 0.740, +0.000 (-0.014 to +0.015), 2/5 folds.
- **Decision:** nothing kept; 16 passes is the closest.

## Entry 12. What makes the CNN's false alarms? (no training)

- **Question:** what causes most false alarms in our data so far? Asked after discussing that aircraft without
  ADS-B are counted as false alarms when the detector hears them.
- **Done:** the false alarms of `cnn` at 5 per station-day on the 44 validation days (each fold with its own threshold,
  as in the score; `cli errors cnn`), 358 alarms on 84 station-days. For each alarm: the closest jet, helicopter and any
  aircraft during it (label tables); the mean of the 37 hand-made features over it; its length, local hour, weather of
  the day. Compared with 5,000 random positive and 5,000 random negative seconds of the same days. Scripts:
  `scripts/analysis/v2/false_alarm_causes.py` and `scripts/analysis/v2/false_alarm_patterns.py`.
- **Result:**
  - **Jets are not the main cause.** A jet within 5 km during 17% (Sauverny) and 19% (Tannay) of the alarms, against
    19% and 30% of random negative seconds; any tracked aircraft within 10 km: 50% and 34%, against 46% and 46%. By a
    first-rule-that-applies split: helicopter within 5 km 3, jet within 5 km 65, other tracked aircraft 5 to 10 km 75,
    **no tracked aircraft within 10 km 215 (60%)**.
  - **Many alarms are pieces of one event.** 56% last 1 s, 75% at most 4 s. Merged when less than 5 s apart, the 358
    alarms make 200 events (171 within 30 s, 166 within 60 s). The 1 s alarms are as confident as the others (median
    highest probability 0.995).
  - **The alarms sound like propellers.** Median over alarms, propeller seconds, random negative seconds: strongest
    line 28, 23, 12 dB above its neighbourhood, at 129, 130, 151 Hz (blade passing range); harmonic fit 9.5, 8.5, 6.2;
    the line moves 4, 5, 59 Hz over the window (stable); azimuth speed 1.6, 1.4, 0.4 °/s (a moving source). A moving
    source (> 1 °/s) with a line above 20 dB: 45% of alarms, 35% of propeller seconds, 6% of negative seconds. The
    elevation of the loudest direction does not separate them (median 24, 25, 25°).
  - **Calm days have more alarms:** per day (both stations) 10.0 when calm, 7.6 rain, 6.9 wind, 6.1 storm. The most
    loaded station-days are calm Tannay days (2025-12-11: 20; 2025-12-02: 17). Not more on weekends (6.9 against 8.4
    on weekdays, only 8 weekend days); no correlation across days with the number of tracked propeller passages
    (-0.01), weak with jet seconds (0.24).
  - **Some confident alarms are at night:** 40 between 23:00 and 05:00 local time; among the 20 most confident, 00:41
    (June), 03:54 (July), 22:10 (December). Light aircraft rarely fly then.
  - **Edges of the flight data:** among the 20 most confident, 4 have a jet at 10.4 to 11.8 km, just beyond the far
    radius; on one side of each station the flight data stops at 8.1 km.
- **Reading:** the largest share of false alarms is a tonal, moving source near 130 Hz with no tracked aircraft
  within 10 km. Candidates: aircraft without ADS-B, aircraft outside the flight data (beyond 8.1 km on one side, or
  loud beyond 10 km), helicopters or other sources at night. The features cannot tell these apart: the model chose
  these alarms because they look like propellers, so looking like one proves nothing. Only a look at the spectrogram
  and direction track of each alarm, against the flight data, can. Flicker inflates our count by about 1.8×.
- **Decision:** merge alarms closer than a few seconds in the false alarm count (entry 14); look at the most confident ones.

## Entry 13. Where does the CNN lose passages, and is the aircraft audible there? (no training)

- **Question:** what are the weak points of our best model? Then: would an audibility filter make sense?
- **Done:** recall of `cnn` per group on the 44 validation days, each fold with its own thresholds (as in the score). Then
  the same for the passages whose sound direction points at the aircraft around its closest approach, and for the others
  (check: the sector of the aircraft is the strongest of 26; 4% by chance). 17 of 1,130 passages have no
  answer. Script: `scripts/analysis/v2/heard_passages.py`.
- **Result, weak groups** (mean recall at 1 to 20 false alarms per station-day, 0.740 for all): elevation 5 to 10° 0.20 (132
  passages), passages under 30 s 0.19 (70), pistons 0.45 (292), closest approach from 3.5 to 5 km 0.55 (371). Strong
  groups: turboprops 0.84, within 2 km 0.86, 30° and more 0.84.
- **Result, audibility** (recall at 10 false alarms per station-day, and score):

  | Passages | Number | At 10 per day | Score |
  |---|---|---|---|
  | direction points at the aircraft | 821 | 93% | 0.859 |
  | direction does not | 292 | 50% | 0.447 |
  | pistons, points | 139 | 80% | 0.685 |
  | pistons, does not | 137 | 32% | 0.269 |

- **Reading:** a large part of what the CNN misses has no visible direction either: half of the pistons are in that case. The
  check is not a measure of audibility: it fails when a louder source covers the aircraft, and the CNN still detects half
  of these passages.
- **Decision:** the main score keeps every passage. Use in training or as a second reading: open.

## Entry 14. How should seconds be grouped into alarms, and does smoothing still help? (no training)

- **Question:** count alarms at most 5 s apart as one, as the first approach does. What does it change for the runs so
  far? Experiment 1e left smoothing open because part of its gain came from the way alarms were counted.
- **Done:** every run scored again from its saved detections on the 44 validation days under three rules: every run of
  consecutive seconds is an alarm (the rule so far); alarms at most 5 s apart are merged; merged, then alarms under 3 s
  dropped, for false alarms and for passages alike (a passage then needs an alarm of 3 s). Smoothing: mean of the
  log-odds over the last n seconds, past only. Three seeds: mean of the log-odds of `cnn`, `cnn_seed1`, `cnn_seed2`.
  Delay: from the start of a passage to its first second above the threshold, at 5 false alarms per station-day.
  Scripts: `scripts/analysis/v2/scoring_rules.py`, `scripts/analysis/v2/smoothing_delay.py`. Check: the first rule gives back 0.7396 for `cnn`. The
  results table is not changed.
- **Result, the rule alone:** every score goes up and the order of the model families stays.

  | Run | Every run | Merged 5 s | Merged 5 s, min 3 s |
  |---|---|---|---|
  | `cnn` | 0.740 | 0.787 | 0.802 |
  | `lightgbm_extra` | 0.645 | 0.687 | 0.706 |
  | `cnn_no_extra` against `cnn` | -0.105 | -0.075 | -0.078 |
  | `cnn_freq_mean` against `cnn` | -0.012 | -0.014 | -0.018 |
  | `cnn_no_direction` against `cnn` | +0.002 | -0.005 | -0.008 |
  | `cnn_epochs16` against `cnn` | +0.015 | +0.001 | +0.001 |
  | `cnn_window10` against `cnn` | +0.008 | -0.015 | -0.023 |
  | `cnn_window60` against `cnn` | -0.098 | -0.055 | -0.030 |
  | `cnn_wide` against `cnn` | -0.019 | -0.025 | -0.003 |

- **Result, smoothing and seeds** (merged 5 s; gain over `cnn` with its 95% interval; folds better):

  | Detections | Score | Gain | Folds | Delay, median | Delay, 90% |
  |---|---|---|---|---|---|
  | `cnn` | 0.787 | | | 18 s | 45 s |
  | smoothed 10 s | 0.808 | +0.022 (0.011 to 0.026) | 5/5 | 20 s | 45 s |
  | smoothed 30 s | 0.822 | +0.035 (0.023 to 0.044) | 5/5 | 27 s | 50 s |
  | smoothed 60 s | 0.809 | +0.022 (0.011 to 0.034) | 5/5 | 35 s | 59 s |
  | 3 seeds | 0.809 | +0.022 (0.011 to 0.031) | 4/5 | 16 s | 42 s |
  | 3 seeds, smoothed 30 s | 0.834 | +0.047 (0.032 to 0.057) | 5/5 | 25 s | 48 s |

  With the 3 s minimum the gains are smaller but keep their sign: +0.020 for 30 s (0.013 to 0.031), +0.016 for 3 seeds,
  +0.031 for both. Averaging the CNN with LightGBM gives nothing (+0.002).
- **Reading:** some earlier differences were flicker. The gain of 16 passes and the lead of the 10 s window disappear once
  alarms are merged; the loss of the 60 s window is halved. Smoothing does more than merge alarms, since it still helps
  afterwards, and it costs about 9 s of delay at 30 s. The length of 30 s is the best of those tried on the same days, so
  its gain is a little optimistic; 20 to 45 s are close.
- **Decision:** merging at 5 s. The 3 s minimum follows in entry 16; smoothing and averaging are kept for the final model.

## Entry 15. The two approaches on the same days (no training)

- **Question:** on common ground, which approach is ahead, and where?
- **Done:** the delivered CNN of the first approach (48,289 weights, trained on 29 study weeks) run on the sound of the second one. Days: the scored validation days of
  the second approach more than one day away from every day the first one used: 26 days, 598 passages. The new models are the five fold models, so no model
  has trained on the day it is scored on. Same seconds for both, each fold with its own thresholds
  for both. Two sets of rules: those of the second approach (with the groupings of experiment 14), and the first approach's own code for events, passes and
  matching, with the passes rebuilt from the same flights. Scripts: `scripts/analysis/v2/first_truth.py`, `compare_approaches.py`,
  `compare_approaches_smoothed.py`, `compare_approaches_gate.py`.
- **Result, rules of the second approach** (share of passages detected at 1, 2, 5, 10 and 20 false alarms per station-day):

  | Rule | Model | 1 | 2 | 5 | 10 | 20 | Score | 15° or more |
  |---|---|---|---|---|---|---|---|---|
  | every run | first CNN | 16% | 24% | 42% | 54% | 67% | 0.404 | 0.497 |
  | every run | `cnn` | 62% | 69% | 77% | 80% | 84% | 0.742 | 0.821 |
  | merged 5 s | first CNN | 24% | 35% | 53% | 67% | 76% | 0.509 | 0.606 |
  | merged 5 s | `cnn` | 67% | 72% | 79% | 84% | 87% | 0.779 | 0.855 |
  | merged 5 s | `lightgbm_extra` | 50% | 57% | 67% | 73% | 79% | 0.654 | 0.726 |
  | merged, min 3 s | first CNN | 23% | 37% | 56% | 70% | 77% | 0.525 | 0.624 |
  | merged, min 3 s | `cnn` | 70% | 74% | 80% | 84% | 87% | 0.791 | 0.870 |

  Difference between `cnn` and the first CNN, merged 5 s: +0.270 (0.220 to 0.331), 5/5 folds; with the 3 s minimum +0.266 (0.214 to
  0.316). Both smoothed over 30 s: 0.811 against 0.533, +0.277 (0.219 to 0.334).
- **Result, rules of the first approach** (441 passages at 15° or more; a hit counts anywhere within 10 km):

  | False alarms counted | Model | 1 | 2 | 5 | 10 | 20 |
  |---|---|---|---|---|---|---|
  | per aircraft overlapped (count of the first approach) | first CNN | 25% | 34% | 49% | 68% | 79% |
  | per aircraft overlapped | `cnn` | 71% | 81% | 88% | 91% | 95% |
  | per alarm | first CNN | 30% | 44% | 65% | 78% | 85% |
  | per alarm | `cnn` | 77% | 84% | 91% | 94% | 96% |

  The 85% that the first approach reports and the 49% at 5 per day are the same model at two points of its curve, about 22 and 5 false alarms per day.
- **Result, groups** (score, merged 5 s, first CNN then `cnn`): 5 to 15° 0.342 and 0.649; 15 to 30° 0.457 and 0.847; 30° or more
  0.736 and 0.862; 3 to 5 km at 15° or more 0.566 and 0.720; pistons at 15° or more 0.629 and 0.704; turboprops 0.545 and
  0.871; Sauverny 0.561 and 0.765; Tannay 0.478 and 0.787. At 5 false alarms per station-day, 306 of the 598 passages are
  detected by both, 168 only by `cnn`, 13 only by the first CNN, 111 by neither.
- **Result, average of the two** (mean log-odds): 0.732 against 0.779 for `cnn` alone (-0.046, -0.075 to -0.021). Pistons at 15°
  or more are the one group where it helps (0.745 against 0.704, 77 passages; not tested).
- **Checks:** under the first approach's rules the model gives 25 to 79% here against 34 to 85% on its own validation days, so it runs
  as intended. The first approach's quality gate would reject 16 of the 52 station-days (all at Tannay, mostly spring 2026), 4 of which
  the second approach leaves out too; without them the gap is +0.226 (0.187 to 0.290). The rules of the first approach find more passages at 15° or more
  than those of the second (452 against 388 before removing unscored ones): the first takes the GNSS altitude, the second the barometric one
  corrected for pressure; aircraft come out 68 m higher (median), 1.5° in elevation.
- **Reading:** the second approach is ahead under both sets of rules, in every group, most of all when few false alarms are allowed and on
  low aircraft. The better results of the first CNN on pistons, 3 to 5 km and Sauverny, read side by side from two sets
  of days, do not hold on common days. This compares two delivered systems: it does not say whether the data, the labels
  or the network makes the difference. LightGBM with the new data and labels is also ahead of the first CNN (+0.145), which
  points to the data and labels. Limits: the choices of the second approach were made on these days; its training holds many days around them
  (one day of gap), while the study weeks of the first approach cover few of these months; only one of these days
  (2025-12-02) is in December to February.
- **Next:** a common rule (entry 16), and a crossed test, the first network on the new data (entry 26).

## Entry 16. When does an alarm detect a passage? (no training)

- **Question:** find the best compromise between the two rules: the alarm overlaps the passage (second approach), or it touches the
  aircraft at any time within 10 km, with 10 s of tolerance (first approach).
- **Done:** the 26 common days, alarms merged at 5 s and at least 3 s long, thresholds at 5 false alarms per station-day.
  Chance hits: the same alarms shifted by 10 to 60 minutes (20 shifts). Script: `scripts/analysis/v2/hit_rules.py`.
- **Result** (all passages; median length of the window):

  | An alarm must overlap | Window | first CNN, recall | first CNN, by chance | `cnn`, recall | `cnn`, by chance |
  |---|---|---|---|---|---|
  | the passage | 86 s | 55% | 3% | 78% | 4% |
  | the passage, 10 s of tolerance | 106 s | 56% | 3% | 79% | 5% |
  | closest approach, -15 to +35 s | 51 s | 56% | 2% | 78% | 3% |
  | any time within 10 km, 10 s of tolerance | 296 s | 60% | 9% | 82% | 12% |

  At 10 false alarms per station-day the order is the same.
- **Reading:** the three short windows agree within 2 points, so the choice between them hardly matters. The 10 km window adds
  3 to 5 points of recall and 6 to 8 points of chance hits. The gap between the two models does not depend on the rule.
- **Under the common rule** (alarms merged at 5 s, at least 3 s long, counted once; the passage with 10 s of
  tolerance), on the 26 common days, with the old rule for reference (`scripts/analysis/v2/common_rule.py`):

  | Rule | Model | 1 | 2 | 5 | 10 | 20 | Score | Score, 15° or more |
  |---|---|---|---|---|---|---|---|---|
  | old | first CNN | 16% | 24% | 42% | 54% | 67% | 0.404 | 0.497 |
  | old | `cnn` | 62% | 69% | 77% | 80% | 84% | 0.742 | 0.821 |
  | proposed | first CNN | 24% | 37% | 57% | 70% | 77% | 0.533 | 0.631 |
  | proposed | `cnn` | 71% | 74% | 81% | 85% | 88% | 0.798 | 0.877 |
  | proposed | `lightgbm_extra` | 52% | 59% | 69% | 76% | 82% | 0.676 | 0.750 |

  Lead of `cnn`: +0.265 (0.213 to 0.314), 5/5 folds; +0.253 and +0.259 with the other two seeds. On the 44 validation days,
  the proposed rule gives 0.810 for `cnn` and 0.714 for `lightgbm_extra`.
- **Decision:** the passage with 10 s of tolerance. With the grouping of entry 14, this is the common rule (§10.2).

## Entry 17. Are these results honest, and what is in the faint passages? (no training)

- **Question:** are the results honest? In the passages that the station "cannot hear", is there really nothing?
- **Done:** four checks, script `scripts/analysis/v2/honesty_checks.py`. Alarms merged at 5 s, at least 3 s long.
- **Leakage:** none found. In every fold, no training day is within a day of a validation day or of a test day, and only
  validation days are scored.
- **The delivered CNN of the first approach runs as intended:** at its own delivered threshold and under its own rules, it finds 82.1% of the passages
  (362 of 441) at 0.82 false alarms per hour on the 26 days. Its own records give 0.848 on average at about 0.9 per hour in
  cross-validation, and 0.808 at 0.60 on the held-out days.
- **Faint passages** (818 passages of the 44 days where both checks exist; `cnn` at 10 false alarms per station-day):

  | Direction points at the aircraft | Tonal line above the background | Passages (pistons) | Found | By chance |
  |---|---|---|---|---|
  | yes | yes | 242 (82) | 96% | 6% |
  | yes | no | 390 (12) | 96% | 6% |
  | no | yes | 92 (43) | 77% | 7% |
  | no | no | 94 (42) | 40% | 5% |

- **When the alarm starts** (5 false alarms per station-day, 923 passages found): 17 s after the aircraft enters the zone and
  25 s before its closest approach (medians); before the closest approach in 92% of the cases.
- **Reading:** "cannot hear" was too strong. Without a visible direction the CNN still finds most passages that have a tonal line,
  and 40% of those with neither, far above chance. Leaving out of training every passage without direction would throw away
  useful examples; the passages with neither sign are the better candidates.
- **Limits that remain:** thresholds are chosen on the days that are scored, for every model; the settings of the second approach were chosen on these
  days, and its training covers the months around them better than that of the first approach. Only the 12 closed test days settle this.

# Second approach, second round: the experiment loop

One change at a time, aimed at a failure, kept only if the gain is clear. The order is in [`2_what_worked_what_failed.md`](2_what_worked_what_failed.md#step-4-the-experiment-loop).

## Entry 18. New references with the winter days, and where the CNN fails (step 0 of the loop)

- **Question:** what do the reference models score on folds that also hold winter days, under the common alarm rule, and what
  does the CNN still miss?
- **Done:** the 17 winter days were drawn at random into the five folds (seed 20261215, each day to the fold with the fewest
  scored days: 13, 12, 12, 12 and 12 scored days; `days.add_fold_days`). Their whole days were built (compact files, features,
  packs); before, only the hours with a propeller or a helicopter existed, and those hours were in training. In the hours both
  versions have, the sound is identical; no hour is faulty. 384 extra days remain. Each fold trains on 2 to 11 days fewer than
  before, because of the gap around its new validation days. Same settings as `cnn` and `lightgbm_extra`. Runs:
  `lightgbm_61days` (laptop), `cnn_61days`, `cnn_61days_seed1`, `cnn_61days_seed2` (Kuma, 20 min each). Analysis:
  `scripts/analysis/v2/reference_weak_points.py`. Curves, one per station: `artifacts/figures/v2/detection_curves_61days.png`.
- **Result** (share of passages detected at 1, 2, 5, 10 and 20 false alarms per station-day; 1,422 passages, 331 pistons):

  | Run | 1 | 2 | 5 | 10 | 20 | Score | Sauverny | Tannay |
  |---|---|---|---|---|---|---|---|---|
  | `lightgbm_61days` | 56% | 64% | 74% | 81% | 86% | 0.721 | 0.730 | 0.717 |
  | `cnn_61days` | 69% | 76% | 84% | 87% | 89% | 0.811 | 0.817 | 0.806 |
  | `cnn_61days_seed1` | 70% | 77% | 84% | 88% | 90% | 0.817 | 0.813 | 0.820 |
  | `cnn_61days_seed2` | 71% | 77% | 83% | 86% | 90% | 0.814 | 0.814 | 0.815 |

  CNN against LightGBM: +0.090 (0.074 to 0.112), 5/5 folds, both stations. Between seeds: +0.006 and +0.003, with intervals of
  about ±0.013.
- **Check on the 44 earlier days:** 0.805 to 0.807 for the new CNN runs, 0.806 to 0.810 for the runs. The new
  split did not change the model; the 17 winter days alone score 0.840 to 0.855, so they are a little easier.
- **Earlier runs under the common rule** (44 days): `cnn` 0.810, `lightgbm_extra` 0.714. The decisions stand, and some results
  are clearer: the 10 s window (-0.022), the average over frequency (-0.020) and LightGBM without direction (-0.020) now lose
  with an interval below zero. The loss of the 60 s window shrinks from -0.098 to -0.029 (-0.065 to +0.008): most of it came
  from how flickering alarms were counted.
- **Where it fails** (mean of the 3 seeds; 234 passages missed at 5 false alarms per station-day):

  | Engine | Distance | Elevation | Passages | Missed | Share of all misses |
  |---|---|---|---|---|---|
  | piston | 3 to 5 km | under 10° | 93 | 82% | 33% |
  | piston | 3 to 5 km | 10° or more | 97 | 38% | 16% |
  | piston | under 3 km | any | 141 | 18% | 11% |
  | turboprop | 3 to 5 km | under 10° | 37 | 67% | 11% |
  | turboprop | 3 to 5 km | 10° or more | 300 | 14% | 18% |
  | turboprop | under 3 km | any | 754 | 4% | 12% |

  Scores by group: pistons 0.548, turboprops 0.895; 5 to 10° of elevation 0.272; under 30 s 0.336; 15° or more 0.883. By season,
  with thresholds chosen on the season's days: winter 0.844, autumn 0.834, spring 0.791, summer 0.758 (Tannay in summer 0.714).
  Aircraft seen in training are found more often (86% against 76% at 5 per day, one seed), but the two groups also differ in
  engine and distance. False alarms at 5 per day (one seed, 514): a jet within 5 km in 30%, a helicopter in 2%, neither in 68%.
- **Reading:** pistons make 23% of the passages and 60% of the misses. The single largest group is pistons both far and low,
  7% of the passages and a third of the misses. Whether they can be heard at all is not settled: experiment 17 found 94
  passages without any visible sign, 42 of them pistons. Summer has the lowest score and the most light aircraft, which is
  what summer 2025 adds to the training (experiment 1 of the loop).
- **Decision:** `cnn_61days` is the base of the loop; its seeds 1 and 2 measure the noise.

## Entry 19. Do the passages of summer 2025 help? (step 1 of the loop)

- **Question:** pistons are 60% of the misses and summer is the weakest season. Do 852 more passages of summer 2025 (153
  pistons) in the training help?
- **Done:** 655 hours of 46 days (2025-06-16 to 08-06), LF only, added to the extra hours (384 days to 430, 8% more sound).
  Left out: 49 empty hours, 3 with a dead microphone, 1 faulty, Sauverny before 2025-06-30, the first approach's held-out days and their
  neighbours. The input values look like those of August 2025. Same settings, two seeds (`cnn_summer`, `cnn_summer_seed1`, Kuma,
  22 min each), each against the base run with the same seed.
- **Result** (61 days, labels with the holes in the flight data removed):

  | Run | 1 | 2 | 5 | 10 | 20 | Score | Against its base |
  |---|---|---|---|---|---|---|---|
  | `cnn_summer` | 71% | 77% | 84% | 87% | 90% | 0.819 | +0.005 (-0.007 to +0.018), 4/5 folds |
  | `cnn_summer_seed1` | 72% | 78% | 84% | 88% | 90% | 0.824 | +0.005 (-0.006 to +0.016), 3/5 folds |
  | mean of both | | | | | | | +0.005 (-0.002 to +0.014), 4/5 folds; Sauverny +0.006, Tannay +0.006 |

- **Reading:** the groups it was meant for do not move: pistons -0.005, summer days -0.005, far and low pistons -0.008;
  turboprops +0.007. The first extra hours multiplied the passages by about 8 and gave +0.08; 10% more of the same kind
  gives nothing measurable. What limits the pistons is not the number of examples alone.
- **Decision:** not kept (the interval contains zero). The base stays `cnn_61days`.

## Entry 20. Does leaving out the passages without any visible sign help? (step 2 of the loop)

- **Question:** some training passages leave no trace we can see. Do they teach the network noise?
- **First, the base again:** `cnn_base` and `cnn_base_seed1` are `cnn_61days` with the holes in the flight data also out of the
  training: 0.819 and 0.822, +0.003 (-0.004 to +0.011), no change. They are the base of the next experiments.
- **Signs of a passage** (`signs.py`, all 10,173 passages outside the test days): the direction of the sound follows the aircraft
  around its closest approach (by chance: 1 passage in 13), or a narrow line stands out in more than 20% of its seconds. On the
  passages of experiment 17 the earlier and the new measure agree on 99% of the directions and 90% of the lines. Without any of
  the two: 17% of the passages.

  | Station | Engine | Passages with sound | Without any visible sign |
  |---|---|---|---|
  | Sauverny | piston | 1,119 | 18% |
  | Sauverny | turboprop | 2,819 | 19% |
  | Tannay | piston | 813 | **50%** |
  | Tannay | turboprop | 4,937 | 10% |

- **Done:** the seconds that belong only to such passages are not used in training (14% of the positive seconds); validation does
  not change. Two seeds (`cnn_drop_faint`, `cnn_drop_faint_seed1`).
- **Result:** 0.811 and 0.810 against 0.819 and 0.822: **-0.010 (-0.019 to -0.003)**, 1/5 folds; Sauverny -0.009, Tannay -0.015.
  Passages at 3 to 5 km lose most (-0.020).
- **Reading:** these passages are useful. What our two simple signs miss, the network still hears in part: it already found 40%
  of them in experiment 17.
- **Decision:** not kept. Passages without any visible sign stay in the training.

## Entry 21. Does weighing pistons 3 times more help? (step 3 of the loop)

- **Question:** pistons are 23% of the passages and 60% of the misses. Does counting their seconds 3 times in the loss help?
- **Done:** weight 3 for every positive second with a piston aircraft in the zone, 1 for the others. Two seeds (`cnn_piston3`,
  `cnn_piston3_seed1`).
- **Result:** 0.790 and 0.798 against 0.819 and 0.822: **-0.026 (-0.037 to -0.017)**, 0/5 folds; Sauverny -0.011, Tannay -0.032.

  | Group | Passages | Base | Pistons × 3 |
  |---|---|---|---|
  | pistons | 331 | 0.553 | 0.599 |
  | turboprops | 1,091 | 0.901 | 0.853 |
  | pistons at 3 km or more, under 10° | 93 | 0.187 | 0.219 |

- **Reading:** the network finds more pistons and pays with more false alarms, which costs turboprops, 3 times more numerous. The
  weight moves the balance between the two; it does not make the network hear better. If pistons mattered more than
  turboprops to IAV, this setting would do it.
- **Decision:** not kept.

## Entry 22. Do the very low frequencies help the CNN? (step 4 of the loop)

- **Question:** the stations also record 0 to 40 Hz (VLF), where the propeller shaft itself turns (about 25 to 45 Hz). Does the
  CNN find more with it?
- **Done:** a second, smaller branch of convolutions reads the VLF spectrogram (200 bins of 0.2 Hz, dB above its own background of
  the last 10 minutes); its output joins the dense layer, with the share of the window that has a VLF. The VLF is hidden in 15%
  of the training windows, so that the network also works without. 143,281 weights. Two seeds (`cnn_vlf`, `cnn_vlf_seed1`).
- **Result:** 0.819 and 0.831 against 0.819 and 0.822: **+0.005 (-0.007 to +0.014)**, 4/5 folds; Sauverny +0.006, Tannay +0.007.
  Pistons +0.017, turboprops +0.001.
- **Reading:** a small gain at best, on pistons, where it was expected; too small for our noise.
- **Decision:** not kept. Tried again on the new base (experiment 30).
- **First attempt lost:** the two jobs ran out of GPU memory while scoring the validation days (windows read 8,192 at a time). Fixed
  with smaller batches, which do not change the result.

## Entry 23. Do full direction maps help, instead of 3 numbers per second? (step 7 of the loop)

- **Question:** the CNN sees the direction of the sound as 3 numbers (elevation, turn, peak). Do the full maps, 180 azimuth and 45
  elevation bins per second, help with far and low aircraft?
- **Done:** the azimuth map of each window is turned so that its main direction sits in the middle, and it wraps around north; it
  has its own branch, and the elevation map another. Both replace the 3 series. A test checks that turning the whole map changes
  nothing, so the absolute azimuth stays invisible (IAV's wish). 154,817 weights. Two seeds (`cnn_maps`, `cnn_maps_seed1`).
- **Result:** 0.830 and 0.829 against 0.819 and 0.822: **+0.009 (+0.002 to +0.017)**, but 3/5 folds; Sauverny +0.012, Tannay +0.010.

  | Group | Passages | Base | With maps |
  |---|---|---|---|
  | pistons | 331 | 0.553 | 0.569 |
  | elevation under 10° | 147 | 0.269 | 0.297 |
  | pistons at 3 km or more, under 10° | 93 | 0.187 | 0.223 |

- **Reading:** the best input change so far, and it moves the groups it was meant for. The interval excludes zero; the rule also
  asks for 4 folds out of 5.
- **Decision:** not kept by the agreed rule, close to it. Tried again on the new base (experiment 30).

## Entry 24. Does a window of 60 s help, with its time steps pooled? (step 8 of the loop)

- **Question:** far and low aircraft stay long in the sky. Does the CNN find more with 60 s than with 30 s?
- **Done:** 60 s of input; after the convolutions, the last time step (now) and the maximum over the steps (what was heard), in
  place of all the steps side by side. Two seeds (`cnn_60s_pool`, `cnn_60s_pool_seed1`).
- **Result:** 0.749 and 0.817 against 0.818 and 0.821, on the seconds that both score. One fold of the first run collapsed
  (0.533); the other nine are at the level of the base.
- **Why a fold collapsed:** 19,724 seconds of it share exactly the same output, 0.988944. The dense layer has 64 ReLU units; on the
  clearest windows all of them were off, and what was left was one constant. No threshold can then separate the surest
  passages from the surest false alarms. The same happened before, unseen: 2 folds of `cnn_window60` (experiment 7) and 1 fold of
  `cnn_wide` (experiment 11). Every other run is clean. Experiment 27 repairs it and tries the 60 s again.
- **Decision:** not kept.

## Entry 25. Does a network that reads a sequence beat the 30 s window? (step 10 of the loop)

- **Question:** averaging the output of the CNN over 30 s helps (experiment 14), so the past holds something the window does not
  use. Does a network with about two minutes of context find it by itself?
- **Done:** a temporal convolutional network (`tcn.py`). The same four convolution blocks, but pooling only in frequency, give 64
  numbers per second; six residual blocks whose filters skip 1, 2, 4, 8, 16 and 32 seconds then look back over 135 s. Every
  filter reads the past only. One output per second, and a loss on all the seconds of a sequence at once: 30,000 sequences of
  240 s per pass, drawn around the same seconds as the windows of the CNN. 117,345 weights, 8 passes, 22 min. Same scored
  seconds as the CNN. Two seeds (`tcn`, `tcn_seed1`).
- **Result:** 0.818 and 0.812 against 0.819 and 0.822: **-0.005 (-0.014 to +0.005)**, 1/5 folds.
- **Reading:** level with the CNN on the whole, but not the same passages: under 10° +0.037, under 30 s +0.037, pistons far and low
  +0.045, against small losses elsewhere. Their average is better than either (0.840 for `cnn_base` with `tcn`, against 0.834 for
  two seeds of the CNN; `scripts/analysis/v2/mix_and_smooth.py`, for information). Its output still gains from a 30 s mean, so the
  training leaves noise in it: experiment 27.
- **Decision:** not kept as it is.

## Entry 26. What made the difference between the two approaches: the data or the network? (step 9 of the loop)

- **Question:** on the 26 days that neither model knows, the new CNN leads the first one by 0.26. Is it the network or the data?
- **Done:** the first network rebuilt (`first_net.py`: two branches that average over time and frequency, 48,289 weights as in
  `src/acras_v1/models/cnn.py`, 20 s windows, VLF and turned direction maps) and trained on the new data with the new procedure: its labels, its
  negatives, 8 passes. Two seeds (`first_net`, `first_net_seed1`, 7 min each on a whole L40S).
- **Result on the 61 days:** 0.750 and 0.770 against 0.819 and 0.822: **-0.060 (-0.080 to -0.048)**, 0/5 folds. It beats the new
  LightGBM by 0.038 (0.018 to 0.053), 5/5 folds.
- **Result on the 26 common days** (598 passages, `scripts/analysis/v2/crossed_test.py`):

  | Model | 1 | 2 | 5 | 10 | 20 | Score |
  |---|---|---|---|---|---|---|
  | first approach, as delivered | 24% | 37% | 57% | 70% | 77% | 0.533 |
  | first network on the new data, seed 0 | 49% | 64% | 75% | 81% | 86% | 0.709 |
  | first network on the new data, seed 1 | 56% | 64% | 76% | 83% | 88% | 0.734 |
  | new CNN, seed 0 | 68% | 74% | 80% | 84% | 88% | 0.789 |
  | new CNN, seed 1 | 67% | 74% | 81% | 85% | 88% | 0.792 |

  Same network with the new data and training: +0.188 (0.142 to 0.231). New network with the same data: +0.069 (0.045 to 0.097).
- **Reading:** about three quarters of the lead comes from the data, the labels and the training together, one quarter from the
  network. "Data" covers several things here: 3 to 4 times more passages (about 8,000 per fold against 2,483 in all for the first approach),
  positives from 5° up instead of 15°, the choice of the negatives. Keeping the position in frequency is what the new network adds: averaging it away already cost the new CNN 0.020
  (experiment 5 under the common rule).
- **Decision:** the new network stays. The ceiling of the first approach came first of all from its data, labels and training, taken together.

## Entry 27. Does a steadier training help? (added to the loop)

- **Why:** two trainings that differ only by their seed disagree, and their average is better than either (+0.016 for two seeds of
  the CNN). A network stops wherever its last steps have thrown it. Can one training end in a quieter place?
- **Done:** three changes, each alone, two seeds each, one shared piece of code (`training.Fitter`):
  - `decay`: the learning rate goes down to 0 along a half cosine instead of staying at 0.001;
  - `average`: the network kept at the end is a running mean of the weights over about the last 1,000 steps;
  - `leaky_head`: the dense units keep a slope of 0.1 when they are off, so that they cannot all switch off (the flaw found in
    experiment 24).
- **Runs:** `cnn_decay`, `cnn_average`, `cnn_leaky`, `cnn_60s_leaky`, `tcn_decay`, `tcn_average`.
- **Result** (mean of two seeds, each against the same network without the change):

  | Network | Change | Scores | Gain | Folds | Kept |
  |---|---|---|---|---|---|
  | CNN | `decay` | 0.815, 0.825 | -0.001 (-0.007 to +0.005) | 2/5 | no |
  | CNN | `average` | 0.824, 0.829 | +0.006 (-0.001 to +0.012) | 4/5 | no |
  | CNN | `leaky_head` | 0.815, 0.824 | -0.001 (-0.009 to +0.007) | 2/5 | no |
  | CNN, `leaky_head` | window of 60 s | 0.815, 0.815 | -0.005 (-0.011 to +0.004) | 1/5 | no |
  | TCN | `decay` | 0.820, 0.828 | +0.009 (-0.001 to +0.016) | 4/5 | no |
  | **TCN** | **`average`** | **0.833, 0.831** | **+0.017 (+0.011 to +0.024)** | **5/5** | **yes** |

- **Against the base of the loop:** `tcn_average` beats `cnn_base` by **+0.012 (+0.002 to +0.022)**, 5/5 folds, Sauverny +0.004, Tannay
  +0.019. Where it gains:

  | Group | Passages | `cnn_base` | `tcn_average` |
  |---|---|---|---|
  | pistons | 331 | 0.553 | 0.583 |
  | turboprops | 1,091 | 0.901 | 0.908 |
  | elevation under 10° | 147 | 0.269 | 0.313 |
  | pistons at 3 km or more, under 10° | 93 | 0.187 | 0.232 |
  | passages under 30 s | 87 | 0.343 | 0.384 |

- **Reading:** the TCN learns from long sequences full of seconds that look alike, so its steps jump more than those of the CNN;
  averaging the weights removes most of that noise. It is close to an average of several models, at the price of one. Once its dense units can no longer switch off, the 60 s window is level with
  30 s: experiments 7 and 24 were right to refuse it, for a wrong reason.
- **Decision:** `tcn_average` is the new base of the loop (two seeds: 0.833 and 0.831). The leaky head costs nothing and removes a
  flaw that hits one fold now and then: proposed for every CNN of the final model.

## Entry 28. Does a second stage that judges the first one help? (step 10 of the loop, second part)

- **Question:** an aircraft makes the output of the network rise and stay high; a car makes it jump. Can a second model learn the
  difference better than a 30 s mean does?
- **Done:** on the laptop, from the saved detections of `cnn_base` and `cnn_base_seed1`. The second stage that judges a fold is trained
  on the four other folds, so it never sees the labels of the fold it is scored on. Three versions:
  - every second, from the last two minutes of the output (value now, means, maxima, time spent high; `second_stage.py`), with
    boosted trees (`two_stage`) or a logistic regression (`two_stage_sum`);
  - whole alarms, once they are over: height, length, level over 2 minutes, agitation of the hour before
    (`scripts/analysis/v2/judge_whole_alarms.py`).
- **Result:**

  | Version | Scores | Against the CNN alone | Against the CNN with a 30 s mean |
  |---|---|---|---|
  | 30 s mean, no training | 0.838, 0.844 | +0.020, +0.023 | |
  | trees, every second | 0.765, 0.772 | -0.051 (-0.059 to -0.041) | |
  | logistic regression, every second | 0.778, 0.784 | -0.039 (-0.047 to -0.030) | |
  | whole alarms | 0.828, 0.840 | | -0.007 (-0.020 to +0.002), 2/5 folds |

- **Reading:** a second stage trained second by second learns to be right on most seconds: it stays high long after a passage and
  flattens the order of the surest alarms, which is what counts at 1 or 2 false alarms per day. Judging whole alarms is as good
  as the 30 s mean from 5 false alarms per day on (+0.01) and worse at 1 per day (-0.06). With about 1,100 passages to learn from,
  a plain mean is hard to beat.
- **Decision:** not kept. The 30 s mean stays the plan for the final model.

## Entry 29. Do 1 Hz bins help the CNN, and the VLF on top? (steps 5 and 6 of the loop)

- **Question:** the CNN sees bands of 5 Hz, which blur a thin tonal line. Does it find more with the 1 Hz spectrogram?
- **Done:** 760 bins of 1 Hz (dB above the background). A first layer with filters 9 Hz wide keeps the maximum of every 5 bins, then the
  same network as before: it learns how to go from 1 Hz to 5 Hz instead of averaging. 105,969 weights, 44 min on a whole L40S (26 GB
  of input). Two seeds alone (`cnn_1hz`) and two with the VLF branch (`cnn_1hz_vlf`).
- **Result** against the CNN at 5 Hz (`cnn_base`):

  | Input | Scores | Gain | Folds | Passes the rule |
  |---|---|---|---|---|
  | 1 Hz | 0.828, 0.833 | **+0.011 (+0.003 to +0.019)** | 4/5 | yes |
  | 1 Hz and VLF | 0.837, 0.827 | **+0.012 (+0.003 to +0.021)** | 4/5 | yes |
  | the VLF, once at 1 Hz | | +0.001 (-0.005 to +0.008) | 3/5 | no |

  With 1 Hz: pistons 0.553 to 0.576, far passages (3 km or more) +0.021, under 10° +0.033, pistons far and low 0.187 to 0.238.
- **Reading:** thin lines matter most for the faint passages, as expected. The VLF adds nothing once the lines are sharp.
- **Decision:** 1 Hz is the best input for the CNN. The base of the loop had moved to the sequence network meanwhile (experiment 27),
  so 1 Hz has to prove itself there: experiment 30.

## Entry 30. What improves the new base, `tcn_average`? (end of the loop)

- **Question:** the inputs tried on the CNN, again on the sequence network; then, once it showed that it learns by heart, three
  answers to that.
- **Done:** one change at a time against `tcn_average` with the same seed, two seeds each. The maps are turned with the main
  direction of the last minute only, so that the network stays causal.
- **Result:**

  | Change | Scores | Gain | Folds | Kept |
  |---|---|---|---|---|
  | 1 Hz spectrogram (`tcn_1hz`) | 0.838, 0.835 | +0.004 (-0.004 to +0.010) | 5/5 | no |
  | VLF (`tcn_vlf`) | 0.831, 0.831 | -0.001 (-0.007 to +0.003) | 3/5 | no |
  | direction maps (`tcn_maps`) | 0.827, 0.836 | 0.000 (-0.009 to +0.007) | 2/5 | no |
  | learning rate down to 0 (`tcn_average_decay`) | 0.820, 0.821 | -0.012 (-0.018 to -0.007) | 1/5 | no |
  | 16 passes (`tcn_passes16`) | 0.819, 0.819 | -0.013 (-0.019 to -0.006) | 0/5 | no |
  | 4 passes (`tcn_passes4`) | 0.818, 0.816 | -0.016 (-0.026 to -0.009) | 0/5 | no |
  | dropout 0.3 (`tcn_dropout`) | 0.832, 0.834 | +0.001 (-0.006 to +0.004) | 4/5 | no |
  | summer 2025 (`tcn_summer`) | 0.840, 0.835 | +0.006 (-0.001 to +0.010) | 2/5 | no |

- **Third seed of the base:** 0.823, lower than the first two (0.833, 0.831). The level of `tcn_average` is its mean over three seeds,
  **0.829**. Against the first reference, seed by seed (`cnn_61days`, three seeds, mean 0.817): **+0.012 (+0.005 to +0.022)**, 5/5 folds,
  Sauverny +0.009, Tannay +0.017.
- **Reading:**
  - The training loss keeps falling with 16 passes (0.080 against 0.100) while the score falls: the network learns its examples by
    heart. 8 passes sit between too little and too much.
  - Summer 2025 gives +0.005 on the CNN and +0.006 here, four seeds out of four above zero, and 1 Hz gives +0.011 and +0.004. Small and
    in the same direction each time, but under what one experiment can prove with 61 days.
  - The two first seeds were a little lucky, which makes every gain of this table look smaller than it is, by up to 0.003.
- **Decision:** nothing kept; the base stays `tcn_average`. For the final model, the group can choose to add 1 Hz and summer 2025 on
  the ground that they never hurt.

## Entry 31. What would averaging the best models give? (for information)

- **Question:** the last step of the plan averages several models and smooths the output over 30 s. How far does that go? Nothing
  is chosen here: no experiment was judged with smoothing or averaging.
- **Done:** mean of the log-odds of the runs, second by second, then the mean over the last 30 s (`scripts/analysis/v2/mix_and_smooth.py`).
- **Result** (61 validation days):

  | Model | Networks | As it is | 30 s mean |
  |---|---|---|---|
  | first reference, one seed (`cnn_base`) | 1 | 0.819 | 0.838 |
  | first reference, three seeds (`cnn_61days`) | 3 | 0.836 | 0.852 |
  | new base, one seed (`tcn_average`) | 1 | 0.833 | 0.856 |
  | new base, three seeds | 3 | 0.841 | 0.860 |
  | CNN at 1 Hz, two seeds | 2 | 0.846 | 0.865 |
  | TCN at 1 Hz, two seeds | 2 | 0.845 | 0.864 |
  | one CNN at 1 Hz and one TCN | 2 | 0.850 | 0.868 |
  | **two CNN and two TCN, all at 1 Hz** | 4 | 0.862 | **0.877** |
  | eleven networks | 11 | 0.860 | 0.874 |

  The best one finds 80%, 85%, 89%, 92% and 93% of the passages at 1, 2, 5, 10 and 20 false alarms per station-day; Sauverny
  0.876, Tannay 0.877. Curves: `artifacts/figures/v2/detection_curves_loop.png`.
- **Reading:** two families together are worth more than more seeds of one: they do not make the same mistakes. Beyond four networks
  nothing is gained. The 30 s mean still adds 0.014 to 0.023 to every model.
- **Limits:** the best of about 20 combinations, chosen and scored on the same days, so a little optimistic. The closed test days will say.
- **Decision:** fixed as the reference to beat (R90).

# Second approach, third round: a new recipe

Every comparison: 61 validation days, common alarm rule, same seeds on both sides. "As it is" is the deciding score of step 3; "30 s mean"
is the same score after the smoothing of the final model. At the start, `tcn_average` (3 seeds): 0.829 as it is, 0.855 after the 30 s mean;
the fixed reference (average of 4 networks, 30 s mean): 0.877.

## Entry 32. Two stations that listen together (no training)

- **Question:** 50 of the 94 pistons missed at 5 false alarms per station-day are found by the other station, 3.8 km away, within 2 min. Can a
  station use what the other one hears?
- **Done:** to the smoothed output of a station, a part of what the other one hears at the same second is added
  (`both_stations.Sum`). Its four numbers are chosen on the four other folds. No network is trained.
- **Result on the fixed reference:** 0.877 to **0.913**, +0.035 (+0.022 to +0.051), 5/5 folds, nearly all of it at Tannay. It looks like the best
  gain of the project, and it is not real:
  - An aircraft over Sauverny is often 5 to 10 km from Tannay. That ring is don't-care for Tannay: an alarm there costs nothing. The
    sum makes Tannay ring for it, without a price.
  - With **strict labels** (an aircraft that stays in the ring is a negative), the same sum gives **-0.005** (-0.012 to +0.003), 0/5 folds.
  - With **one output for the area of both stations**, where no rule can gain in the ring, the sum gives -0.001 against the highest of the
    two outputs (`scripts/analysis/v2/one_area.py`). The area alone is well covered: 81% of its 1,048 passages at 1 false alarm per day.
- **Decision:** not kept. Lesson: a change that uses information from outside the zone has to be scored with the ring counted.

## Entry 33. Eight settings of the sequence network

- **Done:** one change at a time from `tcn_average`, seed 0: context of 4 min 20 s, 128 numbers per second, twice the filters, learning rate 0.0005, 1 or 10
  negatives per positive, batches of 32, sequences of 120 s.
- **Runs:** `tcn_long`, `tcn_wide`, `tcn_channels`, `tcn_lr_low`, `tcn_neg1`, `tcn_neg10`, `tcn_batch32`, `tcn_short_sequences`.
- **Result:** from -0.012 to 0.000 as it is, -0.011 to -0.002 after the 30 s mean. None is better.
- **Reading:** the settings were at a flat optimum. What limits the network is elsewhere. One seed was enough to stop here.

## Entry 34. Harder training examples

- **Question:** the network learns its examples by heart after 8 passes, and misses faint passages. What if each pass brings new, harder ones?
- **Done** (`augment.py`): half of the sequences weakened by up to 10 dB and mixed with another one (powers added, background kept at 0 dB),
  frequencies moved by up to 5%, one part hidden, level changed by up to 3 dB.
- **Runs:** `tcn_mix`, `tcn_stretch`, `tcn_mask`, `tcn_harder`, `tcn_harder16`, `tcn_harder16_wide`, `tcn_harder32`, `cnn_harder16`, `tcn_recipe`.
- **Result** against `tcn_average`:

  | Change | Passes | Seeds | As it is | 30 s mean |
  |---|---|---|---|---|
  | mixed / moved / hidden, each alone | 8 | 1 | -0.005 / -0.003 / -0.008 | -0.003 / -0.003 / -0.005 |
  | all together | 8 | 1 | -0.006 | -0.008 |
  | **all together** | **16** | 3 | **+0.009 (+0.002 to +0.014), 5/5** | **+0.009 (+0.003 to +0.013), 5/5** |
  | all together, twice the filters | 16 | 1 | +0.009 (-0.001 to +0.017) | +0.011 (+0.006 to +0.019) |
  | **all together** | **32** | 1 | **+0.017 (+0.009 to +0.027), 5/5** | **+0.018 (+0.010 to +0.023), 5/5** |
  | window CNN, all together | 16 | 1 | +0.006 (-0.006 to +0.014) | +0.007 |

  On top of the passage weights and the log scale (experiments 37 and 38): +0.003 (-0.003 to +0.009), 3 seeds, not proven.
- **Reading:** 16 passes without harder examples lost 0.013 (experiment 30); with them they win 0.009. They do cure the learning by heart. With
  16 passes, what they bring is mostly what the two other changes bring already; with 32 passes they go further. This opened experiment 46.
- **Decision:** kept, with a long training (experiment 46).

## Entry 35. Learning from its own false alarms

- **Done:** before pass 5, the half-trained network listens to all its training seconds. `harder`: a quarter of the negatives now come from the 2% it
  gets most wrong. `ignore`: the negatives it gives 0.95 or more are left out, in case they are aircraft without a transponder.
- **Runs:** `tcn_own_errors` (`harder`), `tcn_ignore_doubt` (`ignore`).
- **Result** (1 seed): `harder` -0.017 (-0.029 to -0.010), 0/5 folds, -0.006 after the 30 s mean; `ignore` -0.001.
- **Reading:** the loss stays high on those seconds (0.127 against 0.099): the network cannot learn them. They look like propellers, and some may be.
- **Decision:** not kept. Listening to the false alarms should tell; it is not done yet.

## Entry 36. Side tasks: the other aircraft and the distance

- **Question:** two thirds of the surest false alarms have a jet or a helicopter within 10 km. Does the network tell them apart better if it has to
  say what is around? (Experiment 43 shows later that these jets are there by chance.)
- **Done** (`side_tasks.py`): four more outputs, used in training only: a propeller within 10 km, a jet, a helicopter within 5 km, and how close the propeller
  is. Their targets come from the labels.
- **Runs:** `tcn_side`, `tcn_side1`, `tcn_closest_side`, `tcn_log_side`, `cnn_closest_side`.
- **Result**, 3 seeds: on `tcn_average` +0.005 (-0.001 to +0.008), 4/5; on the passage weights **+0.005 (+0.001 to +0.009), 5/5**, and +0.003 after the
  30 s mean. Weight 1 instead of 0.3: no better. Window CNN: -0.004 (-0.011 to +0.001), 2 seeds.
- **Reading:** small and steady for the network that sees two minutes; nothing for the one that sees 30 s. On top of the log scale
  (experiment 38), nothing left: +0.001 (-0.002 to +0.006), 3 seeds.
- **Decision:** not in the recipe. `side` stays in the code, off.

## Entry 37. Passage weights

- **Question:** we count passages, and one alarm is enough to find one. Yet the network is trained to be right at every second, also when the aircraft
  enters the zone at 5 km and nothing can be heard. Should the clearest seconds count more?
- **Done** (`training.closeness_weights`): a positive second weighs 1 at the closest approach, and less by a factor e for every km (or 500 m)
  further away, never under 0.1. Negatives do not change.
- **Runs:** `tcn_closest1`, `tcn_closest05`, `cnn_closest1`, `tcn_focal`.
- **Result:**

  | Network | Change | Seeds | As it is | 30 s mean |
  |---|---|---|---|---|
  | TCN | e per km | 3 | **+0.017 (+0.011 to +0.022), 5/5** | **+0.007 (+0.003 to +0.011), 5/5** |
  | TCN | e per 500 m | 3 | +0.019 (+0.013 to +0.024), 5/5 | +0.006 (+0.002 to +0.010), 5/5 |
  | window CNN | e per km | 2 | **+0.018 (+0.012 to +0.025), 4/5** | **+0.012 (+0.006 to +0.016), 5/5** |
  | TCN | focal loss instead (power 2) | 1 | -0.003 | 0.000 |

- **Reading:** the largest gain of one change since the extra hours. Forced to say yes where nothing is heard, the network was learning to say yes to noise.
- **Decision:** **kept for both networks**, e per km. When two passages touch (3% of them), they are weighed as one
  ([known flaws](2_what_worked_what_failed.md#known-flaws-in-the-training-files-and-the-training)).

## Entry 38. Inputs that bring out the lines of an engine

- **Done** (`tonal.py`), all from the 1 Hz spectrogram:
  - `lines`: the excess of each line over its neighbours after a mean over 8 s, as a second channel;
  - `comb`: the strength of every family of harmonics f, 2f, ... 5f from 50 to 150 Hz, as a branch;
  - `log`: 152 bands that grow by 2% from 40 to 800 Hz, in place of the 5 Hz bands.
- **Runs:** `tcn_lines`, `tcn_comb`, `tcn_log`, `cnn_log`, `tcn_closest_log`, `cnn_closest_log`.
- **Result:**

  | Base | Input | Seeds | As it is | 30 s mean |
  |---|---|---|---|---|
  | `tcn_average` | lines / comb | 1 | -0.003 / -0.005 | +0.001 / 0.000 |
  | `tcn_average` | log | 3 | +0.009 (0.000 to +0.015), 4/5 | +0.010 (+0.004 to +0.014), 4/5 |
  | `cnn_base` | log | 2 | +0.013 (+0.005 to +0.020), 5/5 | +0.013 (+0.007 to +0.019), 5/5 |
  | TCN with passage weights | **log** | 3 | **+0.012 (+0.006 to +0.017), 5/5** | **+0.012 (+0.008 to +0.018), 5/5** |
  | CNN with passage weights | **log** | 2 | **+0.013 (+0.005 to +0.018), 5/5** | **+0.011 (+0.007 to +0.018), 5/5** |

  Pistons gain most: 0.639 to 0.663 on `tcn_average`, 0.644 to 0.680 with the passage weights (30 s mean).
- **Two finer versions, on the passage weights and the log scale** (gains of seeds 0 and 1 from `runs.csv`, as it is): bands that grow by 1%, half as wide (`tcn_log1` -0.006 and
  +0.004, `cnn_log1` +0.002 and -0.002); the log spectrogram stacked with itself at 2, 3 and 4 times each frequency (`tcn_harmonics` -0.003 and +0.004,
  `cnn_harmonics` 0.000 and +0.002). None passes the rule.
- **Reading:** on a log scale an engine that turns faster is the same picture moved, and a filter learned at 80 Hz also works at 120 Hz. It does better than the
  1 Hz spectrogram with a fifth of its size. Hand-made lines and combs add nothing: the network finds them alone.
- **Decision:** **kept for both networks.**

## Entry 39. Other memories

- **Done:** two recurrent layers (GRU, 92,385 weights), or two attention layers over the past (109,417 weights), instead of the dilated convolutions (117,345). Runs `gru` and `attention`.
- **Result** (1 seed): GRU +0.001 (-0.007 to +0.008), attention -0.011 (-0.020 to -0.002). In an average with the CNN, the GRU is worth a TCN: 0.869
  against 0.868 (30 s mean).
- **Decision:** not kept.

## Entry 40. Threshold that follows the last hour (no training)

- **Done:** as radars do, the output loses a part of the agitation of the past 30 min to 2 h (a high quantile of itself, the last 5 min left out).
  Script: `scripts/analysis/v2/adaptive_threshold.py`.
- **Result** on the fixed reference: every setting loses, from -0.001 to -0.007 for the ten best. On each fold the choice is "no correction".
- **Reading:** busy hours are also the hours with many aircraft.

## Entry 41. The eight microphones, taken apart

- **Question:** a third of the pistons leave no visible sign in our spectrogram, which is made from eight microphones. Do they show when the microphones are kept apart? A plane
  wave reaches them all with fixed phases; wind and electronic noise do not.
- **Done** (`scripts/analysis/v2/eight_microphones.py`): 387 clips of one minute of the raw signal (594 MB): the 97 faint pistons of the validation days, 96 clear ones, 194
  moments without any aircraft within 10 km on the same days. For each, the strongest line and the strongest family of harmonics, in the mean power of the
  microphones and in what they hear together (highest eigenvalue of their cross spectra).
- **Result** (how well a measure separates pistons from empty moments; 0.5 is chance):

  | Pistons | Station | Mean, harmonics | Together, harmonics |
  |---|---|---|---|
  | clear | Sauverny / Tannay | 0.95 / 0.86 | 0.81 / 0.82 |
  | faint | Sauverny / Tannay | 0.55 / 0.58 | 0.41 / 0.51 |

- **Reading:** the faint pistons do not come out of the raw signal either. With these measures they are not in the sound; no network will find them all.
- **Decision:** not pursued. Limit: a blind method, without the positions of the microphones.

## Entry 42. Ordinary hours

- **Question:** every extra hour was downloaded because a propeller or a helicopter was there. Do more of the other sounds lower the false alarms?
- **Done** (`ordinary.py`): 1,500 hours without any propeller on the extra days, 1,100 with a jet within 5 km and 400 without; 35 GB of traffic, 1,395 hours kept
  (19 faulty, the rest without sound). 15% more sound in training. Runs `tcn_closest_ordinary`, `tcn_log_all`, `cnn_log_all`.
- **Result** on the TCN with passage weights, 2 seeds: +0.003 (-0.002 to +0.007), 3/5 folds; +0.001 after the 30 s mean. With the log scale and the
  passages of summer 2025 as well (`tcn_log_all`, `cnn_log_all`, 2 seeds each): TCN +0.004 (-0.001 to +0.007), CNN +0.002 (-0.004 to +0.009).
- **Reading:** the network already hears enough jets, and jets do not cause the false alarms (experiment 43).
- **Decision:** not kept.

## Entry 43. What are the false alarms that are left? (no training)

- **Question:** at 1 false alarm per station-day, about 100 alarms in 61 days set the threshold. What are they?
- **Done:** the false alarms of an average of six networks of this round. `false_alarm_aircraft.py`: every aircraft near each alarm, against
  2,710 random negative moments of the same days and hours. `untracked_aircraft.py`: how often the other station rings within 3 min.
- **Result 1, jets are not the cause:** a jet is within 5 km in 22% of the 104 surest alarms and 34% of the 438 others, against **37% of the random
  moments**. Types are the usual airliners; 99% come from the aircraft itself (ADS-B), so a propeller taken for a jet is not the explanation either.
- **Result 2, many are aircraft:** the stations are 3.8 km apart. A machine on the ground is heard by one of them; an aircraft crosses both zones.

  | The other station also rings within 3 min | 1 per day | 2 per day | 5 per day |
  |---|---|---|---|
  | of a detected real passage (piston / turboprop) | 37% / 49% | 48% / 52% | 56% / 56% |
  | **of a false alarm (with another false alarm)** | **20%** | 16% | 17% |
  | of a false alarm moved by 20 to 60 min (chance) | 1% | 2% | 3% |
  | **estimated share of aircraft among the false alarms** | **42% (23 to 60%)** | 29% (17 to 41%) | 27% (19 to 36%) |

  The pairs are not explained by known jets (within 8 km in 39% of the pairs, 50% at random). They come by day, 9:00 to 18:00, as light aircraft do; the other
  alarms come at every hour, one in six between midnight and 6:00.
- **Reading:** a good part of what we count as false is an aircraft that the flight data does not know: light aircraft in Switzerland may fly without ADS-B.
  This bounds what any model can do at 1 false alarm per day, and it means that the real false alarm rate is lower than the one we report.
- **Again with the model of experiment 47:** 19% (2 to 38%) at 1 per day, 32% (17 to 47%) at 2, 29% (19 to 38%) at 5. The share at 5 per day holds (27 to 29%);
  the 42% at 1 per day does not, it rests on 100 alarms. A jet is within 5 km in 23% of the 99 surest alarms, 32% of the others, 37% of the random moments: same
  conclusion.
- **Limits:** the estimate assumes that unknown aircraft ring at the other station as often as known ones. It says nothing about one given alarm: that takes listening.
- **Decision:** the score does not change (removing only the errors that help us would be unfair). The estimate is reported next to it.

## Entry 44. Direction maps, again

- **Question:** the maps of azimuth and elevation brought nothing to the first TCN (experiment 30). Do they help the better one?
- **Done:** `dir` instead of the three direction numbers, on the passage weights and the log scale. The azimuth map is turned around the main direction of
  the last minute, so the true azimuth stays hidden from the network. Runs `tcn_log_maps`, `cnn_log_maps`, `tcn_recipe32_maps`, `cnn_recipe32_maps`, `tcn_big64_maps`.
- **Result:**

  | Network | Base | Seeds | As it is | 30 s mean |
  |---|---|---|---|---|
  | TCN | weights, log, 8 passes | 3 | +0.006 (+0.001 to +0.013), 4/5 | +0.005 (0.000 to +0.010), 4/5 |
  | TCN | the same, harder examples, 32 passes | 2 | +0.008 (0.000 to +0.016), 4/5 | +0.008 (+0.001 to +0.014), 5/5 |
  | window CNN | weights, log, 8 passes | 2 | +0.003 (-0.002 to +0.013), 3/5 | +0.008 (0.000 to +0.013), 4/5 |
  | **window CNN** | **the same, harder examples, 32 passes** | 2 | **+0.022 (+0.013 to +0.031), 5/5** | **+0.019 (+0.012 to +0.025), 5/5** |

- **Reading:** the maps hold 270 numbers per second instead of 3, so they are easy to learn by heart. Once the examples change at each pass, the window CNN
  can use them, and it comes level with the sequence network.
- **On the larger sequence network of experiment 46** (64 passes, 2 seeds): **-0.005** (-0.011 to +0.004), 1/5 folds. Its training loss falls much lower: with that size and
  that length it learns the maps by heart again.
- **Decision:** kept for the window CNN; the larger sequence network keeps the three direction numbers.

## Entry 45. An answer 30 s later

- **Question:** the networks only use the past. How much is lost by it?
- **Done** (setting `late`): the probability of second t is given at t + 30 s. It still runs live; the alarm comes half a minute later.
  Runs `tcn_late15`, `tcn_late30`, `tcn_log_late30`, `tcn_recipe32_late30`, `tcn_recipe32_late60`, `tcn_big64_late30`.
- **First try** on `tcn_average`, 1 seed, as it is: +0.003 (-0.007 to +0.009) with 15 s, +0.007 (-0.003 to +0.016) with 30 s.
- **Result**, 2 seeds, on the passage weights and the log scale: **+0.010 (+0.003 to +0.017), 4/5**, and +0.007 (+0.003 to +0.012) after the 30 s mean. With
  the long training of experiment 46, 3 seeds: **+0.015 (+0.009 to +0.022), 5/5**, and +0.015 (+0.009 to +0.018) after the 30 s mean; passages found at 1
  false alarm per day go from 81.6% to 84.2%. On the network with twice the filters and 64 passes, 2 seeds: +0.009
  (+0.006 to +0.020), 5/5. 60 s instead of 30 s (1 seed): +0.008 (+0.002 to +0.015) more, +0.003 after the 30 s mean.
- **Decision:** left to the group, as it changes what the detector is. It is not in the final model.

## Entry 46. The recipe, trained longer

- **Question:** the networks learned their examples by heart after 8 passes. The harder examples of experiment 34 change at each pass. How long can the training be now,
  and does a larger network help?
- **Done:** the recipe is passage weights, log scale, averaged weights, harder examples (half of them mixed and weakened by up to 10 dB, 5% in frequency, one
  hidden part, 3 dB in level). Then 16, 32 or 64 passes, and two or four times the filters.
- **Runs:** `tcn_recipe`, `tcn_recipe32`, `tcn_recipe64`, `tcn_recipe32_wide`, `tcn_big64`, `tcn_huge32`, `tcn_recipe64_hard`, `tcn_recipe32_all`, `tcn_big64_all`, `cnn_recipe32`,
  `cnn_recipe64`, `cnn_recipe64_maps`.
- **Result:**

  | Network | Change | Against | Seeds | As it is | 30 s mean |
  |---|---|---|---|---|---|
  | TCN | harder examples, 16 passes | 8 passes without them | 3 | +0.003 (-0.003 to +0.009) | |
  | TCN | **harder examples, 32 passes** | 8 passes without them | 3 | **+0.012 (+0.007 to +0.018), 5/5** | +0.011 (+0.007 to +0.015), 5/5 |
  | TCN | **64 passes** | 32 | 3 | **+0.006 (+0.002 to +0.010), 5/5** | +0.010 (+0.005 to +0.012), 5/5 |
  | TCN | twice the filters (465,089 weights), 32 passes | 117,345 weights | 1 | +0.011 (+0.004 to +0.018), 4/5 | +0.010 (+0.006 to +0.016), 5/5 |
  | TCN | **twice the filters, 64 passes** | 117,345 weights, 64 passes | 3 | **+0.007 (+0.001 to +0.011), 4/5** | +0.004 (+0.001 to +0.009), 5/5 |
  | TCN | four times the filters (1,851,777 weights), 32 passes | twice | 1 | -0.002 (-0.009 to +0.003), 1/5 | -0.003 |
  | TCN | still harder examples (80% mixed, up to 15 dB, 8%, two hidden parts, 5 dB), 64 passes | 64 passes | 1 | +0.002 (-0.006 to +0.009) | -0.001 |
  | TCN | summer 2025 and the ordinary hours too, 32 passes | 32 passes | 3 | +0.003 (-0.001 to +0.007), 4/5 | +0.005 (+0.001 to +0.008), 5/5 |
  | TCN | the same, twice the filters, 64 passes | without them | 1 | +0.001 (-0.008 to +0.008) | 0.000 |
  | window CNN | harder examples, 32 passes | 8 passes without them | 2 | +0.006 (0.000 to +0.014), 4/5 | +0.009 (+0.004 to +0.014), 4/5 |
  | window CNN | 64 passes | 32 | 1 | +0.002 (-0.004 to +0.011) | +0.004 |

- **Reading:** this changes a conclusion of experiment 33. Twice the filters was worth nothing with 8 passes on the same examples; it is worth 0.007 to 0.011 when the
  examples change. The network was short of varied examples, not of size. Four times the filters is too much.
- **Decision:** harder examples, 64 passes and twice the filters for the sequence network; harder examples and 64 passes for the window CNN.

## Entry 47. The final model

- **Question:** the same form as the fixed reference (two sequence networks and two window CNNs averaged, 30 s mean), with the new recipe. What does it give?
- **Done:** the form was written in `report/5_decisions.md` (R91) before the last networks had finished training, so as not to pick the best of the many averages tried in this round.
  One part changed afterwards, by the keep rule: the sequence networks take the three direction numbers, as the maps lose on them (experiment 44). So: `tcn_big64`,
  `tcn_big64_seed1`, `cnn_recipe64_maps`, `cnn_recipe64_maps_seed1`. With the maps in all four, as first written,
  the result is 0.906, and 84.5% at 1 false alarm per day.
- **Result**, share of passages found, 61 validation days:

  | False alarms per station-day | 1 | 2 | 5 | 10 | 20 | Mean |
  |---|---|---|---|---|---|---|
  | fixed reference  | 79.9% | 84.8% | 88.7% | 91.8% | 93.4% | 0.877 |
  | **final model** | **85.7%** | **88.3%** | **92.2%** | **93.6%** | **94.9%** | **0.910** |
  | the same, sequence networks that answer 30 s later (`tcn_big64_late30`) | 86.2% | 89.9% | 92.5% | 94.0% | 95.4% | 0.916 |

  Gain over the reference: **+0.032 (+0.026 to +0.041), 5/5 folds**, +0.027 at Sauverny and +0.038 at Tannay; +0.039 as it is. The late answer adds 0.006 (+0.003 to +0.011), 5/5.

  | Group (mean over the five rates) | Passages | Reference | Final model | Late answer |
  |---|---|---|---|---|
  | turboprops | 1,091 | 0.934 | 0.958 | 0.962 |
  | pistons | 331 | 0.691 | 0.750 | 0.765 |
  | closest at 3.5 to 5 km | 455 | 0.738 | 0.798 | 0.814 |
  | elevation 5 to 10° | 147 | 0.403 | 0.483 | 0.510 |
  | pistons at 3 km or more, under 10° | 93 | 0.355 | 0.454 | 0.486 |
  | shorter than 30 s | 87 | 0.439 | 0.508 | 0.533 |
  | elevation 15° or more | 1,002 | 0.939 | 0.963 | 0.967 |

- **Reading:** at 1 false alarm per day, 14.3% of the passages are missed instead of 20.1%. Every weak group gains, the far and low pistons most (+0.10). The sequence network
  alone does nearly as well (0.899 on average over 3 seeds); the average adds 0.01.
- **Limits:** about sixty changes were compared on the same 61 days, so this score is a little optimistic. The 12 test days tell: 0.889 (entry 54).
- **Decision:** proposed as the final model; taken as such in R92, without the late answer.

# Second approach, fourth round: what is still missed

At 1 false alarm per station-day the final model misses 203 of the 1,422 passages. 92 of them are found at 5 per day, 39 more at 20 per day, 72 never.

## Entry 48. Are the short passages real? (no training)

- **Question:** 55 of the 203 missed passages last less than 30 s, and 30 of the 72 that are never found. Is there an aircraft behind them?
- **Done** (`scripts/analysis/v2/short_passages.py`): the positions received from 60 s before to 60 s after each of the 1,422 passages.
- **Result:**

  | Length | Passages | Found at 1 / 5 / 20 per day | Touch only the edge of the zone | Fewer than 2 positions received |
  |---|---|---|---|---|
  | under 10 s | 38 | 24% / 34% / 47% | 29 | 16 |
  | 10 to 30 s | 49 | 47% / 63% / 80% | 35 | 1 |
  | 30 to 60 s | 170 | 71% / 85% / 90% | 19 | 0 |
  | longer | 1,165 | 92% / 96% / 98% | 3 | 0 |

  - Most short passages are real aircraft that touch the edge of the zone (closer than 5 km for a few seconds).
  - **17 passages rest on one position or none.** Eight of them are a single isolated position, with nothing 150 s before or after: the label is one second long. Two more come from
    a jump of the aircraft at 775 m/s, a position error. The model finds none of the 17 at 1 false alarm per day.
  - Steps backwards or impossible speeds (36 passages) are no harder to find than the others: 72% at 1 per day.
- **What a cleaner rule would change:** without the 17, the final model goes from 85.7% to 86.8% at 1 per day, and the fixed reference from 79.9% to 80.9%. The
  ruler moves by one point for both; no model gets better.
- **Decision:** left open, as the rule is common to both approaches: "a passage counts if at least two positions were received during it". It looks at the flight data
  only, never at a model. Nothing is changed for now.

## Entry 49. Are some false alarms aircraft with a broken track? (no training)

- **Question:** the labels leave out 60 s after a track stops near a station. The aircraft flies on. Do false alarms come from there?
- **Done** (`scripts/analysis/v2/broken_tracks.py`): for the 521 false alarms of the final model and 5,210 random moments of the same station, day and hour: did the track of
  a propeller, or of an aircraft of unknown type, start or stop so near that it could be within 5 km at that moment, at its own speed?
- **Result:** track broken within 2 min: 2.9% of the alarms, 2.6% of the random moments; within 5 min: +2.8 points (-0.8 to +6.3); within 10 min: +5.4 points (+1.3 to +9.2).
- **Reading:** broken tracks explain at most a few false alarms in a hundred. The unknown aircraft of experiment 43 are not aircraft we lost; they were never in the flight data.
- **Decision:** the 60 s stay.

## Entry 50. A window CNN with twice the filters, with the new recipe

- **Question:** twice the filters gave the sequence network 0.007 once its examples changed at each pass (experiment 46). Does the window CNN gain the same way?
- **Done:** `cnn_big64_maps`: 32, 64, 128 and 128 filters (372,065 weights) instead of 16, 32, 64 and 64, everything else as `cnn_recipe64_maps`. 2 seeds.
- **Result:** +0.003 (-0.001 to +0.008), 4/5 folds as it is; +0.003 (-0.001 to +0.006), 3/5 after the 30 s mean. In the final average, in place of the two smaller
  CNNs: 0.912 instead of 0.910, and 85.6% instead of 85.7% at 1 false alarm per day.
- **Reading:** the window CNN is not short of size. What it sees, 30 s, limits it more.
- **Decision:** not kept: the interval holds zero.

## Entry 51. Direction maps that are hidden half of the time

- **Question:** the direction maps cost the larger sequence network 0.005 (experiment 44): it learns them by heart. Do they help when it cannot rely on them?
- **Done** (setting `dir_hide`): `tcn_big64_hidden` sees the three direction numbers and the full maps; in training, the maps of half of the
  sequences are set to zero. In detection it always sees them. 1 seed.
- **Result:**

  | Against | As it is | 30 s mean |
  |---|---|---|
  | `tcn_big64`, no maps | +0.002 (-0.005 to +0.010), 4/5 | +0.003 (-0.003 to +0.008), 3/5 |
  | `tcn_big64_maps`, maps always there and no direction numbers | +0.009 (0.000 to +0.016), 5/5 | +0.008 (+0.002 to +0.014), 5/5 |

  In the final average, in place of `tcn_big64`: 0.909 instead of 0.910. As a fifth network: 0.912, against 0.911 with a third seed of `tcn_big64`.
- **Reading:** hiding them cures the learning by heart. What is left of the maps adds nothing to the three numbers for a network that hears two minutes.
- **Decision:** not kept: the interval holds zero. The setting `dir_hide` stays in the code, off by default.

## Entry 52. A CRNN with the new recipe

- **Question:** can a CRNN help? With the old recipe, a recurrent memory was level with the dilated convolutions (+0.001, experiment 39). Is it better now that the
  examples change at each pass?
- **Done** (setting `memory = "gru"`): `crnn_big64` has the same convolutions on the frequencies as `tcn_big64`, then two recurrent layers (GRU) instead of the
  dilated convolutions: 366,017 weights against 465,089. Same recipe, same days, same seed. 1 seed.
- **Result** against `tcn_big64`:

  | | As it is | 30 s mean |
  |---|---|---|
  | alone | -0.007 (-0.015 to +0.002), 1/5 | **-0.013 (-0.019 to -0.006)**, 1/5 |
  | in the final average, in place of `tcn_big64` | 0.900 instead of 0.901 | 0.908 instead of 0.910 |
  | in the final average, as a fifth network | 0.901 | 0.909 (a third seed of `tcn_big64`: 0.911) |

- **Reading:** alone, it loses most after the 30 s mean. In the average it brings less than one more seed of the network we have, so its mistakes
  are not different enough to help.
- **Limits:** one seed, and no search on its own settings (learning rate, width, number of layers).
- **Decision:** not kept, no second seed: the rule written before the run was to stop if it loses.

## Entry 53. The larger sequence network, 128 passes

- **Question:** 16, 32, then 64 passes were each better than the one before (experiment 46). Are 128 better still?
- **Done**: `tcn_big128`, the same as `tcn_big64` with 128 passes instead of 64. 2 seeds, about 2 h 08 per fold. Scored on Kuma.
- **Result** against `tcn_big64`:

  | | As it is | 30 s mean |
  |---|---|---|
  | alone, 2 seeds | **-0.008 (-0.013 to -0.002)**, 0/5 | -0.005 (-0.009 to -0.001), 0/5 |
  | in the final average, in place of the two `tcn_big64` | 0.899 instead of 0.901 | 0.908 instead of 0.910 |

- **Reading:** the loss on the training examples goes on falling, from 0.080 after 64 passes to 0.068 after 128, while the score on the validation days goes down. Even with
  examples that change at each pass, the network ends up learning them by heart. 64 passes are enough.
- **Decision:** not kept. No longer training is tried.

# Second approach: the final scoring

## Entry 54. The test days, once

- **Question:** does the score of the final model hold on days that nothing was chosen on?
- **Done** (`final_test.py`): the final model (0.910 on validation), its thresholds and its calibration were committed first
  (06938bb), then the 12 test days were scored once, on Kuma. The five fold models score the 24 station-days one by one. 210 passages (44 pistons, 166 turboprops); one more has no sound.
- **Result, same score as on validation:** **0.889** (95% interval over the 12 days: 0.812 to 0.939), against 0.910. The five fold models agree: 0.886 to 0.891.
  Sauverny 0.876, Tannay 0.895. The two sequence networks alone 0.883, the two window CNNs alone 0.880: the average is the highest here too.
- **Result at the thresholds fixed on validation** (what a user gets):

  | False alarms per station-day aimed at | Obtained (95% interval) | Passages found (95% interval) | Pistons | Turboprops |
  |---|---|---|---|---|
  | 1 | 1.6 (1.0 to 2.2) | 85.9% (78 to 91) | 64% | 92% |
  | 2 | 2.8 (2.0 to 3.8) | 87.8% (81 to 93) | 71% | 92% |
  | 5 | 6.8 (5.0 to 8.7) | 90.8% (84 to 96) | 84% | 93% |
  | 10 | 13.3 (10.3 to 16.8) | 92.3% (85 to 97) | 88% | 93% |
  | 20 | 26.0 (20.5 to 32.4) | 92.8% (85 to 97) | 89% | 94% |

- **Calibrated probability:** Brier score 0.0040, skill 0.55 (validation 0.0049 and 0.63).
- **Without Tannay on 2026-04-25 and 2026-04-28** (50 Hz hum, left out as planned): 0.888. The hum is not what costs.
- **Reading:** the model holds on new days. The score is 0.021 lower; with 12 days the interval is wide enough to hold both values, so the size of the loss is not known well. The detector
  rings 1.3 to 1.6 times more often than aimed at: thresholds read on a few validation days are a little too low for new days. Two days are weaker than the others at 1 false alarm per
  day: 2026-08-19 (about half of 18 passages found) and 2026-04-25 (about half of 9).
- **Figures:** [`v2_detection_curve_test_days.png`](figures/v2_detection_curve_test_days.png) (test against validation) and
  [`v2_detection_curve_test_days_by_station.png`](figures/v2_detection_curve_test_days_by_station.png) (per station). Numbers: [`final_test.json`](../artifacts/tables/v2/test_days/final_test.json).
- **Decision:** none is taken from these days. The model and its thresholds stay as they are; the weak days are described, not repaired.
