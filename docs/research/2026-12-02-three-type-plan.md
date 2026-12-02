# ACRAS research plan: PROP/JET/HELI

Date: 2026-12-02.

**Sources.** Three audits (data inventory, pass-level separability probe, prior art and code reading) and two experiment designs:
- **Design A** (PROP-first, E0-E15).
- **Design B** (3-type-first, E0a-E7).

**Data scope.** Every number is an aggregate over study days. eval_days and robustness_days are excluded.

**Headline.** The binary PROP CNN stays the headline. The 3-type model is research. Where the designs disagreed and which one wins each point is in section 10.

---

## 1. Question and hypotheses

**Primary question.** Do explicit JET and HELI targets raise pooled PROP recall_core at <= 1 false alarm per daytime hour? The threshold is set on val days. The comparison is against a binary model trained on the same windows with the same augmentation.

**Second question (the bar).** Which binary levers raise the same metric more cheaply? A 3-type model is worth having only if it beats them. They are also the only route to a headline change before Task 20.

**Third question (interest only).** Can a HELI or JET head be measured honestly with our data? Does a HELI head recognise helicopters, or only a few known airframes?

**Prior: expect about zero PROP gain from typed heads.**
- At the pass level, PROP-vs-JET AUC is 0.990 with three classes and 0.989 binary (same passes, features and folds).
- The binary model already trains on JET/HELI windows as negatives.
- At 3 km, 86% of the CNN's false alarms were wrong_type. That is close to chance: JET/HELI truth intervals cover 72-74% of daytime (85-86% upper bound).

| id | hypothesis | tested by |
|---|---|---|
| H1 | Most wrong_type rows are not acoustic confusion. They are time coincidence, co-hits or multi-pass rows. The acoustically caused excess over a time-shift null is < 10 points of FA, and removing it raises recall_core by < 0.02. (A H1-H2, B H1) | X1 |
| H2 | Explicit JET/HELI targets raise recall_core by >= 0.02 over the matched binary model. Expected: null. (A H9, B H2) | X6, X9, X10, X13 |
| H3 | Shared-trunk sigmoid heads do at least as well as a 4-way softmax. Softmax loses on PROP passes flown with a concurrent jet. (A H10, B H3) | X11 vs X9 |
| H4 | Overlap mixing is a bigger lever than the class split, for the binary model too. In training, PROP seconds never have a jet within 10 km; the test truth counts PROP passes flown during jets. (A H5, B H5) | X2, X8, X10 |
| H5 | Up-weighting or adding OTHER windows captures whatever the typed heads would, with no new classes. (A H6) | X7, X18 |
| H6 | Score post-processing or model averaging raises recall_core by >= 0.02. (A H3-H4) | X4, X5, X3 ensemble |
| H7 | The separation is tonal and harmonic at window level too. Finer LF resolution helps most at 3-5 km. (A H7, B H7) | X6, X16 |
| H8 | A 30 s window adds more than smoothing the 20 s scores does. (A H8) | X17 vs X4 |
| H9 | The HELI head recognises helicopters, not known airframes. (A H11, B H6) | X14 |

Dropped: B H4 (a shared trunk helps HELI more than an independent HELI detector). With 218 HELI passes the paired minimum detectable difference is 0.15-0.2, so this programme cannot decide it.

---

## 2. Data reality (key audit numbers)

### Pass counts

Airborne passes, elevation at closest approach (CPA) >= 15 deg, study days only:

| class | <= 3 km | <= 5 km | <= 5 km with sound at CPA | airframes (<= 5 km) | core sound on disk (5 km) |
|---|---|---|---|---|---|
| PROP | 2,123 | 2,873 | 2,873 (100%) | 367 | 54.1 h |
| JET | 43,649 | 53,494 | 26,941 (about 50%) | 4,936 | 379.1 h |
| HELI | 153 | 159 | 117 (74%) | 33 | 1.8 h |

- **PROP per CV group** (<= 5 km): 701 / 626 / 673 / 465 / 408. The 3-5 km band adds 750 passes, 26% of the new core.

### HELI under the R43 HELI core (3 km, no elevation cut)

- 307 airborne passes; 218 have sound (184 at Sauverny, 34 at Tannay).
- Per CV group: 44 / 57 / 44 / 35 / 38. About 6 per val group (31 on all val days).
- 37 airframes. The top airframe is 34% of passes and the top 5 are 58%; each of the top 5 appears in 4-5 of the 5 groups.
- 12 type codes, EC45 about half. 4.7 h of core sound.
- The 15 deg cut would remove 74% of HELI.

### Downloads

- **JET needs none.** Covered JET passes are 9.4 times PROP.
- **HELI:** the 89 uncovered HELI passes within 3 km cost 23.5 h of sound and 0.08 GB (89 sequential requests). They bring HELI to about 307 passes.
- **No balanced set.** A balanced 3-type set is out of reach: PROP parity at >= 15 deg would take about 3,300 days. HELI stays at <= 13% of PROP even with no elevation cut.

### Station and season

- **Class by station.** Tannay holds 81% of JET passes within 5 km. Sauverny holds 81% of HELI at >= 15 deg.
- **Background.** Tannay's background is louder by about 7 dB over 35-650 Hz, 24 dB in 35-80 Hz and 21 dB in 400-650 Hz.
- **Season balance is adequate** (summer / winter): PROP 1,539 / 1,334, JET 13,884 / 13,057, HELI 69 / 48.
- **VLF is all zeros from June to early August 2025** at both stations, so 17-25% of passes have no VLF.

### Overlap and unlabelled aircraft

- Share of core seconds with two or more typed aircraft within 5 km: PROP 15.1%, JET 7.0%, HELI 27.4%.
- Share where the class aircraft is the only one within 7 km: 72.4 / 78.9 / 53.7%.
- UNKNOWN/OTHER is 0.7% of passes within 5 km; these become UNSURE.
- These shares count only aircraft visible in ADS-B, so they are lower bounds.

### Separability (pass level; an upper bound, not window-level)

- **Setup:** isolated passes at >= 15 deg within 3 km, using the 21 s centred on the CPA.
- **Overall:** macro-F1 0.950. Recall PROP 0.958 / JET 0.956 / HELI 0.917.
- **Spectral shape carries it.** Tonal and spectral-shape features alone give macro-F1 0.958, against 0.876 for absolute levels and 0.745 for kinematics. The top feature is the prominence of the strongest 35-200 Hz line.
- **HELI signature:** dominated by VLF, tonal, VLF peak about 19 Hz.
- **3-5 km:** PROP-vs-JET AUC is 0.982. Recall at a 1% JET false-positive rate drops from 0.87 to 0.40, but that point rests on about 3 jets.
- **Station:** a model trained and tested on Sauverny alone gives macro-F1 0.966, so station identity is not what separates the classes.

### Current results (3 km core, before R43)

| model | recall_core | FA/h |
|---|---|---|
| baseline (HGB) | 0.685 +- 0.102 | 0.67 |
| CNN | 0.886 +- 0.040 | 0.58 |

- **CNN pooled false alarms:** 1,218, of which 1,044 (85.7%) are wrong_type.
- **Baseline:** 81% of its false alarms are wrong_type.
- **5 km results:** the 5 km tables arrive with tonight's rerun.

### Code facts checked read-only in the task-18 worktree

1. **One wrong_type row per (event, overlapped JET/HELI pass interval +- match_tol_s).** `evaluate._match_event` skips the row only when every event second inside that interval is also inside a PROP interval. So:
   - an event that hits a PROP and spills into jet-only time counts as both a hit and a false alarm;
   - an event spanning k jets counts as k false alarms.

   `threshold_for_far` counts both false_alarm and wrong_type rows.
2. **Truth radii.** Arrival is 10 km for JET and PROP and 5 km for HELI. The PROP core is 5 km at >= 15 deg (R43).
3. **PROP training labels are jet-free.** A PROP training second needs n_zone == 1, meaning no JET, UNKNOWN or OTHER within 10 km. Training never sees PROP together with a jet.
4. **Stored OTHER windows are drawn uniformly.** The quota is 2 x PROP per station-week (`_build_week`), so stored HELI windows exist only where the draw happened to land. Count them after tonight's build.
5. **Typed targets can be joined.** Windows carry station, ts (window end) and label, so typed targets can come from the labels parquet (nearest_cls, nearest_km) without a rebuild.
6. **The HGB baseline is deterministic.** `BaselineModel` seeds from the module-level CFG and early-stops on a given X_val, so the harness check can require an exact match.
7. **Run time.** Windows scale with core seconds (2.2 times at 5 km against 3 km). Expect about 1.2-1.5 h per 5-fold CNN run and 0.8 h for HGB. Re-time from tonight's run.

---

## 3. Models to train

All CNNs share these settings:
- the same `_Net` trunk, `_inputs` and `rotate_azimuth` (spec 6.7: no absolute bearing);
- time-reversed training copies (R40);
- early stopping on val PROP AP;
- `predict_proba` returns P(PROP), so the unchanged headline path scores every model.

| id | model | why | reference |
|---|---|---|---|
| M0 | Binary CNN (current), seeds 0, 1, 2 | Headline reference, seed noise floor S, and a 3-seed ensemble arm | none |
| M1 | Binary HGB, 20 current features | Reference. Deterministic, so it gives an exact harness check. Partner for averaging. | none |
| M2 | Binary HGB + 8 bearing-free tonal/VLF features: 35-200 Hz strongest-line prominence and frequency, harmonic spacing and strength, flatness, VLF-over-LF level, VLF tonality, VLF peak frequency. VLF features are NaN when VLF is missing. | Tests the probe's features at window level. Control for M3. | M1 |
| M3 | 4-class HGB (NONE/PROP/JET/HELI) on M2's features | Cheapest clean test of classes against features. sklearn 1.9.1 handles multiclass natively with class_weight and X_val. | M2 |
| M4 | Binary CNN, OTHER windows weighted x3 in the BCE loss | Binary alternative to a JET class. If jet sound causes false alarms, weighting jets should catch it. | M0 |
| M5 | Binary CNN + training-only overlap mixing | Supplies the missing PROP+jet training case. Matched control for M6 with mixing. | M0 |
| M6 | Typed CNN: shared trunk, 3 sigmoid heads (PROP/JET/HELI; background = 0,0,0), with and without mixing | Primary typed model. Polyphonic SED prior art favours multi-label outputs. | M0 (no mixing), M5 (mixing) |
| M7 | Typed CNN: 4-way softmax, no mixing, inverse-sqrt class weights with logit adjustment | Prior art predicts it loses during overlaps. Run once to show it. | M6 no-mix |
| M8 | Binary CNN on stored + HELI-supplement windows (cnn_sup) | Matched control for M6 trained with the supplement, so extra data cannot pass for a class effect. | none |
| M9 | M6 with the test group's HELI airframes purged from training and val | HELI generalisation to unseen airframes | M6 with supplement |

### Typed-model training settings

- **Loss:** per-head pos_weight.
- **Sampler:** a WeightedRandomSampler aiming for batches of about PROP 1 : JET 1 : HELI 0.5 : NONE 2.
- **PROP score:** the pre-registered PROP score is P(PROP) as is.
- **Secondary PROP rules, chosen on val only:**
  - P(PROP) / sum of heads;
  - a veto, P(PROP) x (1 - max(P(JET), P(HELI))).

### Not trained, and why

- **Independent one-vs-rest JET/HELI CNNs (B E3b).** H4 is undecidable with this much HELI data. The veto idea is tested at no cost with M6's heads.
- **Pretrained audio models (PANNs/AST/BEATs/YAMNet).** Our input is one magnitude spectrum per second over 0-800 Hz with direction histograms. About 87M parameters against a few thousand passes would overfit.
- **Focal loss.** Only if HELI val AP collapses.
- **Doppler-slope features.** Kinematics was the weakest feature group in the probe, and R40 time reversal flips the slope's sign.
- **A VLF-present flag channel.** It needs its own binary control. Add it only if the VLF-missing stratum differs by more than 0.10.

---

## 4. Experiment matrix

| id | change vs current | metric | cost h | download? | depends on |
|---|---|---|---|---|---|
| **Stage 0: one instrumented run, then analysis from the cache** | | | | | |
| X0 | Scratch runner repeats run_cv for M0 (seed 0) and M1 and caches per-second val-day and test-slot scores, truth and thresholds | Reproduces tonight's cv_cnn.csv / cv_baseline.csv (Gate 0b) | 2.2 | no | R43 rerun finished and stable |
| X1 | No training. False-alarm attribution: split rows into co-hit / pure / multi-pass; time-shift null; false alarms per hour in JET (5 km) / HELI (3 km) core seconds against empty sky; oracle ceilings U (generous), C (causal) and E (excess over null) | Excess wrong_type share with 95% interval; rate ratio (Poisson CI); change in recall_core at re-chosen thresholds | 0.5 | no | X0 |
| X2 | No training. Missed core PROP passes, stratified | Recall_core (Wilson) and share of misses by: concurrent JET/HELI within 5 km and +-60 s; band (<= 3 or 3-5 km); station; season; type group (PC12, DH8D/AT7x, piston singles, other); elevation bin; VLF-missing period | 0.3 | no | X0 |
| X3 | M0 with seeds 1 and 2; 3-seed probability mean | Seed SD (S = 2 x SD); pass-level discordance; ensemble change in recall | 2.4 | no | X0 |
| X4 | Score transforms applied before events_from_scores: trailing mean 3/5/10 s, trailing median 5 s, hysteresis (delta logit 1, 2), minimum duration 5/8 s, centred mean 5/11 s (latency ablation only). event_merge_s, event_min_s and match_tol_s stay frozen. | Change in recall per config; a val-selected config; check at match_tol_s = 5 | 1.0 | no | X0 |
| X5 | Average CNN and HGB scores (mean probability, mean logit, rank) | Change in recall against the CNN alone, with and without the X4 winner | 0.2 | no | X0, X4 |
| **Stage 1: training, no window rebuild** | | | | | |
| X6 | M2 and M3; typed targets joined from labels | M3 - M2 and M2 - M1 change in recall; 4x4 window confusion; per-class AP; permutation importance; per station and type | 2.0 | no | X0 |
| X7 | M4 (OTHER weight x3) | Change in recall vs X0; false-alarm composition | 1.2 | no | X1 (Gate 1 not "dead"), X3 |
| X8 | M5 (binary + mixing, p = 0.3) | Change in recall vs X0; overlapped vs isolated stratum | 1.2 | no | X2, X3 |
| X9 | M6 sigmoid, no mixing, stored windows | Change in recall vs X0; concurrent-jet stratum; veto rule; per-class diagnostics | 1.3 | no | X1 (Gate 1), X3, X6 |
| X10 | M6 sigmoid + mixing | Change in recall vs X8 (effect of the heads) and vs X0 (total) | 1.3 | no | X8, X9 |
| X11 | M7 softmax, no mixing | Change in recall vs X9 and X0; concurrent-jet stratum | 1.3 | no | X9 |
| **Stage 2: HELI/JET heads (interest only; PROP must not drop)** | | | | | |
| X12 | HELI supplement from sound already on disk: every OTHER end with a HELI typed target, stride 5 s, no quota, written to a scratch windows directory, deduplicated by (station, ts) | HELI windows and passes per group and station; HELI:PROP window ratio; share in the VLF-missing period | 0.5 | no | X6 |
| X13 | M8 (cnn_sup) and the best M6 arm, both trained on stored + supplement windows | PROP change in recall vs M8; HELI pass recall (3 km, no cut) at an FA-only per-class threshold; JET per-second AP; confusion matrices | 2.5 | no | X10, X12 |
| X14 | M9 (airframe-purged HELI) | HELI recall on unseen vs seen airframes (airframe bootstrap); PROP unchanged | 1.2 | no | X13 |
| X15 | Download the 89 uncovered HELI passes within 3 km (no cut) into a separate data root, then rerun X12-X14 | As X13/X14 on about 307 HELI passes. PROP is compared on the original slot set only. | 1.5 + 4.2 | **yes**: 23.5 h of sound, 0.08 GB, 89 requests with the owner's key | X14, rule DL |
| **Stage 3: rebuild levers in a scratch data root (binary)** | | | | | |
| X16 | lf_bin_hz 5 -> 2 (307 LF + 40 VLF columns); M0 and M2 | Change in recall vs X0 and vs X6's M2; 3-5 km band | 3.9 | no | X3, X6, rule R |
| X17 | window_s 20 -> 30 | Change in recall vs X0 and vs X0 + the X4 winner | 2.8 | no | X3, X4, rule R |
| X18 | other_pos_ratio 2 -> 6 (NONE quota unchanged) | Change in recall vs X0 and X7; false-alarm composition | 2.7 | no | X1, X7, rule R |
| X19 | Confirmatory run: winning stack, 3 seeds, pre-registered, no further tuning | Win rule against the 3-seed reference (X0 + X3) | 4.5 | no | every arm that won |

**Budget.**

| stage | laptop hours |
|---|---|
| Stage 0 | 6.6 |
| Stage 1 | 8.3 |
| Stage 2 | 4.2 (9.9 with X15) |
| Stage 3 | 9.4 |
| X19 | 4.5 |

- **Decisive core:** stage 0 plus X6, about 8.6 h.
- **Everything:** about 33 h if every gate opens.
- **Downloads:** only X15 downloads anything.

---

## 5. Evaluation protocol

### Folds

- Use the 5 R38 week groups and `fold_split` unchanged: per fold, 3 training groups, 1 val group and 1 test group.
- Noise maps come from training groups only (`_fold_maps`).
- Time-reversed copies, mixing and the HELI supplement apply to training windows of that fold's training groups only. Mixing partners come from the same groups. Val and test windows are never mixed.

### Thresholds

- **PROP:** per fold, `threshold_for_far` on the val group's continuous val days, for <= 1.0 false alarm (false_alarm + wrong_type) per daytime hour.
- **Per-class heads (typed models only):** FA-only thresholds on the same val days. Take the lowest threshold at which head events matched to no pass of that class (false alarms + cross-triggers) stay <= 1 per daytime hour. No HELI positives are needed, which matters because there are about 6 per val group.

### Headline metric

- **Definition:** pooled recall_core of scorable R43 core PROP passes (airborne, <= 5 km, >= 15 deg at CPA) on test-group slots (kinds prop, other, none), at the val threshold.
- **How it is reported:**
  - 5-fold mean +- std;
  - pooled, with a Wilson 95% interval;
  - next to pooled test FA/h, all hours and daytime only, with Poisson 95% intervals;
  - with the false-alarm composition: false_alarm; wrong_type split into co-hit, pure and multi-pass; untracked.

### Paired comparison

Every arm is compared with its named reference on the same folds, the same test slots and the same scorable core passes:
- an exact McNemar test (binomial on discordant passes), Holm-corrected within its stage;
- a 2,000-repeat week-cluster bootstrap 95% CI of the change in pooled recall;
- the per-fold change.

The test-slot set is frozen. New slots from X15 never enter a PROP comparison. A paired recall-vs-FA/h curve over 0.25-2 FA/h on test slots is a diagnostic only, never a selection tool.

### Strata

Strata for every arm:
- band (<= 3, 3-5 km);
- station;
- season;
- concurrent JET/HELI within 5 km and +-60 s;
- type group;
- elevation bin;
- VLF-missing period (June to early August 2025).

### Per-class event metrics (typed models; interest only)

- **HELI:**
  - pass recall in the 3 km core with no elevation cut, plus the >= 15 deg subset;
  - pooled with Wilson and airframe-cluster bootstrap intervals;
  - per station and per type (EC45 against the rest);
  - seen against unseen airframes (X14).
- **JET:**
  - per-second (segment) AP and F1 in the 5 km core, plus pass recall.
  - Event-level JET FA/h is reported but flagged as degenerate, because JET truth covers about 72% of daytime.
- **Per-class one-vs-rest window AP** for every typed model.

### Confusion

- **(a) Window level:** pooled 4x4 (NONE/PROP/JET/HELI) on test windows at the per-class thresholds, as counts and row-normalised. Sigmoid models get extra "none" and "multi" columns. The HGB uses argmax.
- **(b) Pass level:** true-class core pass against {PROP event, JET event, HELI event, missed, several}.
- **(c) Per-head false alarms:** false_alarm, cross-trigger by class, and untracked.

### Intervals and power

| quantity | interval | power |
|---|---|---|
| PROP recall | Wilson | About 2,300-2,600 pooled core passes; half-width about +-0.012 at recall 0.9; paired minimum detectable change about 0.015-0.02 |
| FA/h | Poisson | |
| Paired changes | week-cluster bootstrap | |
| HELI | airframe-cluster bootstrap | 218 passes: about +-0.05 pooled at recall 0.8, +-0.12 per fold, +-0.28 if outcomes follow the airframe (effective n about 7); minimum detectable difference 0.15-0.2 |

Fold mean +- std is reported but never used for a decision.

### Never done

- Score eval or robustness days. `score_slots` raises on overlap, and supplement and download planning run `assert_not_eval`.
- Choose anything on test folds.
- Add a typed kind to `cv.FINAL_KINDS`.

---

## 6. Decision rules

### Start gates

- **G0 (start).** No research compute until three things hold:
  - tonight's R43 rerun has finished, and labels, noise maps, inaudible.parquet, calibration.json and windows are no longer changing;
  - the 5 km cv_cnn.csv and cv_baseline.csv exist;
  - research jobs will not run alongside the team's Task 18 jobs on the same laptop.
- **G0b (harness).** X0's HGB must reproduce cv_baseline.csv exactly: the same per-fold thresholds and counts. X0's CNN must agree within |change in pooled recall_core| <= 0.02, with fold thresholds of the same order. Otherwise fix the harness; nothing downstream is trusted until then.

### G1: after X1

Two ceilings decide the 3-type route:
- **U (upper bound):** remove every false alarm overlapping a JET (5 km) or HELI (3 km) core interval +- 10 s, on val and test, and re-choose the threshold.
- **E (expected):** remove only the excess-over-null share of pure wrong_type rows, averaged over 50 random draws.

Let S = 2 x the X3 seed SD.

| condition | verdict | what runs |
|---|---|---|
| U < 0.02 | Dead: typed heads cannot raise PROP recall | Skip X7 and X9-X11 for headline purposes. X6 still runs (cheap; also tests features). If the team wants JET/HELI numbers, run one X9 as interest only. |
| U >= 0.02 and E < max(0.02, S) | Null expected (pre-registered) | Run X9 and X10. No HELI download. |
| E >= max(0.02, S) | Open | Full stage 1 and stage 2. |

The causal ceiling C (false-alarm peak within +-15 s of a sound-arrival CPA at <= 3 km) is reported beside U and E. It is not part of the gate.

### G1b: a property of the metric

If co-hit plus multi-pass rows are more than 30% of the wrong_type rows on val days, tell the team. No model can remove those rows. Changing `match_events` would need a separate ruling and is out of scope here.

### W: win rule (every arm against its named reference)

All six must hold:
1. Pooled change in recall_core >= max(0.02, S).
2. Exact McNemar p < 0.05, Holm-corrected within the stage.
3. The week-cluster bootstrap 95% CI excludes 0.
4. The change is >= 0 in at least 4 of 5 folds.
5. Pooled test FA/h, all hours and daytime, is no higher than the reference's Poisson 95% upper bound.
6. No station loses more than 0.03.

An arm that fails is dropped. It is not tuned further on test folds.

### Rules for typed heads

- **T (typed heads).** A typed model counts only if it passes W against the binary model with identical windows and augmentation:
  - X9 against X0;
  - X10 against X8;
  - X13 against cnn_sup;
  - for HGB, M3 against M2.

  Beating X0 with mixing on is a mixing effect, not a class effect. If M3 - M2 <= -0.02, drop X11.
- **S (softmax).** Sigmoid is the default. Softmax is ruled out if it fails to beat X9 under W, and H3 is confirmed if it loses >= 0.03 against X9 on the concurrent-jet stratum.
- **V (veto).** The post-hoc veto rule is rejected if it lowers PROP recall on the concurrent-jet stratum by >= 0.02.

### Rules for binary levers

- **M (mixing priority).** X8 runs first in stage 1 if X2 shows both:
  - overlapped core passes with recall >= 0.05 below isolated ones;
  - overlapped passes making up >= 15% of misses.

  If X8 passes W, it goes to the team as a headline candidate for a ruling, whatever happens to the typed arms.
- **P (post-processing).** Adopt the X4 winner only if it passes W and its gain holds at match_tol_s = 5. Once adopted, apply it identically to every later arm and its reference.
- **R (rebuilds).** Stage 3 runs only if stage 1 produced at least one win, and only before the cutoff.
  - **X18:** only if X7 wins or comes within 0.01, or X1's JET-core false-alarm rate ratio is >= 3.
  - **X16:** only if M2 beats M1 under W, or X2 shows a 3-5 km recall gap of >= 0.05.
  - **X17:** read against X0 + the X4 winner. If smoothing already gives the gain, the longer window is redundant.
  - 1 Hz LF and 40 s windows are outside this two-week window.

### HELI and downloads

- **H (HELI claims).** HELI results are descriptive. Paired HELI differences under 0.15 are declared not detectable. A HELI detector is claimed only if both hold:
  - X14's unseen-airframe HELI recall has an airframe-bootstrap lower bound >= 0.5;
  - it is within 0.2 of the seen-airframe recall.

  Otherwise the head is labelled "airframe recognition, not established" and is not passed to the other teams as evidence.
- **DL (download).** X15 runs only if all of the following hold:
  - G1 is open, or the team explicitly asks for HELI numbers;
  - X14's unseen-airframe recall is >= 0.6 with an interval wider than 0.4, or the team asks for it;
  - the sound goes into a separate data root;
  - the headline is already frozen.

  X15 must not lower PROP recall by more than S. Never download JET or 3-5 km HELI. Extending the flight history is out of scope.

### Stopping and headline changes

- **STOP.** If two consecutive stages produce no win, stop. The R43 binary CNN stays the headline, and the null result is written up with its intervals.
- **HC (headline change).** Two things are needed:
  - X19, a single pre-registered 3-seed run of the combined stack, passes W against the 3-seed reference; gains from separately won levers are not assumed to add up;
  - a team ruling (R44 or later) before the train-final cutoff, proposed as Wed 9 Dec end of day; move it to the team's actual train-final date.

  After the cutoff, every result is report material only.
- **SEL (selection hygiene).** Every grid, decision rule, mixing p, class weight and sampler ratio is written down before the run and chosen on the val group only. Secondary PROP rules carry a multiplicity note.

---

## 7. Risks and threats to validity

### Leakage

- **HELI airframes cross folds.** The top airframe is 34% of HELI passes, and 75% of covered HELI passes come from airframes seen in 3 or more groups. Week-grouped CV therefore measures known airframes; X14 is the only generalisation test. PROP is milder: PC12 is 52% of passes but there are 367 airframes. Report per type.
- **Label and window builds must match.** The typed join is valid only if labels and windows come from the same build. The label-equality assert must fail loudly otherwise.
- **The supplement can duplicate stored windows.** Supplement windows are deduplicated by (station, ts) and taken from training groups only.
- **The val group is used three times:** early stopping, the threshold and rule selection. For HELI (about 6 val passes per group) that is why the HELI thresholds are FA-only.
- **Both stations hear the same flights** (3.7 km apart). Week grouping keeps both stations of a flight in the same group.
- **Eval and robustness days** are guarded by `score_slots` and `assert_not_eval`.

### Label noise at 3-5 km

- **R43 moved the PROP/JET core to 5 km.** The probe holds AUC 0.982 against 0.989, but the strict end of the ROC degrades, and the 1% point rests on about 3 jets.
- **Audibility marking (R43) handles part of this.** Report the <= 3 and 3-5 km bands separately everywhere.
- **The typed join uses nearest_cls.** That can be an on-ground, GROUND or out-of-core aircraft. Such ends get target -1, are excluded and are counted.
- **JET+HELI windows get one class.** A window with both a JET and a HELI core is stored as a single class.
- **UNKNOWN (0.7%)** becomes UNSURE.

### HELI power

- 218 passes now (307 after X15), 34 of them at Tannay. The minimum detectable difference is 0.15-0.2.
- Tannay HELI numbers give no evidence on their own.
- HELI never drives a headline decision.

### Station and season shift

- Class presence is tied to station: Tannay has 81% of JET, Sauverny 81% of HELI.
- Tannay's background is about 7 dB louder (20-24 dB at the band edges), which masks the quiet HELI signature most.
- Without absolute bearing, a station's noise floor could still stand in for class. Every arm is reported per station, and rule W(6) blocks one-station wins.
- VLF is zero from June to early August 2025, so a model can learn "zero VLF means summer 2025". HGB gets NaN; every arm reports recall inside and outside that period.

### Overlap of sources

- Mixed seconds: 15% of PROP, 7% of JET and 27% of HELI core seconds.
- Training labels make PROP seconds jet-free, while the test truth counts PROP passes flown during jets.
- Mixing only approximates a two-source scene: a power sum of hum-relative dB, and summed, rotated direction histograms. p and gain are ablated, and the false-alarm clause of W catches unrealistic mixtures.
- Natural-overlap windows (B E6) are deferred.
- Sources not in ADS-B make every overlap share a lower bound.
- A softmax cannot represent overlap; this is H3.

### Metric structure

- wrong_type rows are written per (event, pass), including co-hits and multi-pass events.
- Test slots are biased toward passes, so attribution is read on val days first, where the threshold binds.
- JET truth covers about 72% of daytime, so event-level JET metrics are degenerate.

### Multiplicity

- There are about 20 arms. Grids are pre-registered, selection is val-only, Holm correction is applied per stage, and there is one confirmatory run (X19).
- MPS seed noise can exceed small gains; S scales the win bar.

### Operations

- **The live pipeline imports the task-18 worktree.** All code goes in a new branch or worktree.
- **`build_dataset._remove_stale` deletes files under its own `processed/windows`.** Rebuilds use a scratch data root with raw/ and interim/ symlinked read-only and never point at data/processed.
- **`features.N_LF` and `_BANDS` are fixed at import time.** For X16, patch `acras.config.CFG` before importing any other acras module, and assert N_LF.
- **Compute contention.** Research shares the laptop's MPS and CPU with Task 18.
- **Compute estimates are extrapolated.** Re-time them from X0.

### Data handling

- Score caches and scratch windows stay local and are reported only as aggregates.
- They are deleted at research freeze.
- X15 downloads run one request at a time with the owner's key, on study days only.

---

## 8. Sequencing (2-17 Dec)

| day | research | gate or deliverable |
|---|---|---|
| Wed 2 Dec (tonight) | R43 5 km rerun runs. Code only, in a new branch: runner with cache, attribution and statistics helpers, class-swap evaluation, typed join, mixing, typed models, tests on the tiny_study fixture. No reads of in-flux files. | Tests green |
| Thu 3 Dec | Check G0. X0 (2.2 h), then X1, X2, X4, X5 from the cache (about 2 h). Overnight: X3 (2.4 h). | G0b |
| Fri 4 Dec | Read G1 (U, E, S) and G1b, and send the team a one-page note. X6 (2 h). Overnight: X8, plus X7 if G1 is not dead. | G1, rule M |
| Sat 5 Dec | X9 and X10 (2.6 h). X12 (0.5 h) if G1 is open or the team wants HELI. | |
| Sun 6 Dec | X11 (1.3 h). Overnight: X13 (2.5 h) if X12 ran. | |
| Mon 7 Dec | Stage-1 readout and stop rule. Draft rulings for binary levers that won. Overnight: the first gated rebuild (X18, X16 or X17). | Rules W, T, S, R |
| Tue 8 Dec | Second gated rebuild if it fits. Task 18 work starts; research compute runs only when the laptop is idle. | |
| Wed 9 Dec | X19 (4.5 h) if any lever won. Team ruling by end of day: the cutoff for headline changes. | HC |
| Thu 10 - Fri 11 Dec | Interest stage: X14; X15 only under rule DL, into a separate data root, after the headline freeze. Per-class tables. | Rules H, DL |
| Sat 12 Dec | Research freeze. Aggregate tables and figures for a report appendix (CV only). Delete caches and scratch windows. | |
| 13-17 Dec | Task 20. No research compute. Research models are never scored on eval or robustness days. | |

---

## 9. Code changes needed

**Where.** All changes go in a new branch and worktree off development, for example `aaduval/research/typed-heads`. Nothing is edited in task-18. During these two weeks, no existing module under src/acras changes; the work is three new files.

### 1. `src/acras/research.py` (new)

- **`run_cached(model_factory, cfg, cache_dir, folds=None)`**
  - Repeats `cv._run_folds` and `_fit_bundle` with the same calls (`fold_split`, `_fold_maps`, `_windows`, `_with_time_reversed`, `val_day_slots`, `score_slots`, `threshold_for_far`, `_test_slots`, `_truth`, `evaluate_segments`, `cv_table`).
  - Takes an injected model factory, so `make_model` and the registry stay untouched.
  - Caches val and test `ScoredSegment`s, truth frames and thresholds under `cache_dir`.
  - Writes tables only to the scratch `cfg.out_root`.
- **`match_tagged`**: calls `evaluate._match_event` once per event and tags each row with its event, for the co-hit / pure / multi-pass split.
- **Attribution and statistics helpers**: `shift_null`, `oracle_ceilings` (U, C, E), `fa_rate_ratio`, `strata_recall`, `transform_scores` (the X4 grid), `average_scores`, `paired_stats` (exact McNemar via `scipy.stats.binomtest`, week-cluster bootstrap; reuses `wilson_interval` and `poisson_interval`).
- **`as_target(passes, cfg, target)`**: per-class event metrics without editing `evaluate.py`.
  - Swaps the cls labels of `target` and PROP in the passes table.
  - Returns cfg' with `core_km['PROP']` = `core_km[target]`, swapped arrival radii, and `elev_cutoff_deg` = 0 for JET/HELI.
  - The unchanged `truth_passes`, `match_events` and `threshold_for_far` then score the target head, with cross-triggers coming out as wrong_type.
  - It is the identity for PROP.
- **`build_heli_supplement(cfg, scratch_cfg)`**
  - Reuses `select_days`, slots, `_day_features`, `_day_labels`, `end_candidates`, `_day_windows` (which runs `assert_not_eval`) and `_write_week`.
  - Keeps every OTHER end whose typed target is HELI, with no quota and so no random draw (no new `_KIND_STREAM` entry).
  - Writes under `scratch_cfg`'s `processed/windows`, so `load_windows(scratch_cfg, …)` reads it.
  - Deduplicates by (station, ts) at load time.

### 2. `src/acras/models/typed.py` (new)

- **`typed_targets(ws, cfg) -> int8[n]`**
  - Joins `nearest_cls` and `nearest_km` from `labels/{station}/{day}.parquet` by (station, ts).
  - Mapping: NONE = 0, PROP = 1; OTHER with a JET within `core_km['JET']` = 2; OTHER with a HELI within `core_km['HELI']` = 3; anything else = -1, excluded and counted.
  - Asserts that the parquet label equals `ws.label` for every window end.
- **`typed_features(x)`**: `window_features(x)` plus the 8 tonal and VLF columns, with VLF set to NaN when missing. `window_features` and `FEATURE_NAMES` stay untouched.
- **`TypedBaselineModel`**
  - The same `HistGradientBoostingClassifier` settings on 4 classes, with balanced `sample_weight_val`.
  - `predict_proba` returns the P(PROP) column; `predict_proba_all` returns [n, 4].
- **`mix_batch(spec, az, el, y, partners, rng, p, gain_db)`**
  - Mixed spec = 10·log10(10^(a/10) + 10^((b+g)/10) − 1), with g uniform in −10..0 dB.
  - az/el = sum of the two histograms after a random roll of the partner's azimuth.
  - Target = union of the two.
  - Partners only from training windows with the same VLF availability; applied after time reversal.
- **`TypedCnnModel(CnnModel)`**
  - Parameters: `heads=('PROP',) | ('PROP','JET','HELI')`, `softmax: bool`, `mix_p: float`, `other_weight: float`.
  - Replaces `self._net.head[-1]` with `nn.Linear(_HEAD_UNITS, n_out)`. `forward`'s `squeeze(1)` does nothing when n_out > 1, so `cnn.py` is not edited.
  - Per-head `pos_weight` or class-weighted cross-entropy, a `WeightedRandomSampler` for typed modes, and early stopping on val PROP AP.
  - `predict_proba` returns P(PROP); `predict_proba_all` returns all heads.
  - One class covers X7-X11, X13 and X14.

### 3. `tests/test_research.py` (new)

- `run_cached` with the baseline factory on the `tiny_study` fixture produces a table equal to `run_cv('baseline')`.
- `as_target(PROP)` leaves `truth_passes` output unchanged.
- `typed_targets`: the mapping is correct, and the assert fires on a label mismatch.
- `mix_batch` invariants:
  - a 0 dB partner with g = 0 leaves spec unchanged;
  - az/el totals add;
  - the target is the union;
  - partners never cross VLF availability.
- `TypedCnnModel` returns `predict_proba` of the right shape, and its binary no-mix mode on CPU matches `CnnModel` on tiny data.

### 4. Deliberately unchanged

`cv.FINAL_KINDS`, `cv.make_model`, `detector._ModelTypes` / `MODEL_TYPES`, `evaluate.py`, `dataset.py` (including `_KIND_STREAM` and `_build_week`), `labels.py`, `features.py`, `cnn.py`, `config.py`. The research runner builds models itself and never saves bundles.

### 5. Deferred until after Task 20

- An additive `other_cls` column (class of the nearest other_core aircraft) in `labels.label_station_day` and `LABEL_COLS`, with `tests/test_labels.py` updated, at the next relabel.
- A `target=PROP` parameter threaded through `evaluate._truth_row`, `truth_passes`, `_match_event`, `match_events`, `_band_counts`, `summarize` and `threshold_for_far`, with a test that the default output is unchanged. It would replace `as_target`.

### 6. Only if a binary lever wins and is ruled into the headline

- Mixing: `cfg.augment_mix_p` (default 0.0) used in `CnnModel.fit`, plus a `_mix` `run_suffix`.
- Post-processing: a cfg score-transform flag (default off) applied before `events_from_scores`.
- Each with a test that the default output is unchanged.

### 7. Stage 3 rebuilds

- Use the `build_dataset` function, never the `acras` CLI, on a scratch data root (raw/ and interim/ symlinked, its own processed/).
- Patch `acras.config.CFG` before importing any other acras module, and assert `features.N_LF`.
- Results go to a scratch `out_root`.

---

## 10. Merge decisions (Design A vs Design B)

| # | point | A | B | decision and why |
|---|---|---|---|---|
| 1 | Scope | Binary levers plus typed arms | Typed arms first | **Both.** A's binary levers are the bar the typed arms must clear and the only route to a headline change. B's typed core is the research question. A's rebuild levers move to stage 3, gated and before the cutoff only. |
| 2 | Harness | Cache CNN and HGB | Cache CNN only | **A.** HGB is cheap and deterministic, so it gives an exact reproduction check. Averaging and the HGB pair need it. |
| 3 | Attribution | Oracle generous / causal ceilings, rate ratio | Co-hit / pure / multi-pass split, excess-over-null ceiling | **Union.** B's split is checked against `_match_event`. B's E is the expected ceiling that opens the expensive path; A's U is the upper bound that closes it. A's rate ratio and causal variant are reported too. |
| 4 | Time-shift null | Shift false-alarm events | Circular shift of all events | **B's circular shift** within each segment (no lost edges, durations kept), applied to events with no hit, 200 repeats. Val days are the primary readout because the threshold binds there. |
| 5 | Typed HGB | Gated after E1/E8 (E9) | Ungated 2x2 (E1) | **B.** It costs 2 h and separates classes from features in one run. Its binary arm (M2) is a baseline lever in its own right. |
| 6 | HELI download timing | Last, gated (E14) | Early, before E3 (E2) | **A on timing, with a new constraint:** download into a separate data root after the headline freeze. New slots in the shared data root would change headline window builds and test slots during Task 18. The download does not affect the PROP question. B's quantities (89 passes, 23.5 h, 0.08 GB) are used. |
| 7 | Supplement | None before E14 | Supplement plus cnn_sup control | **B,** and earlier: the supplement can be built from the 218 HELI passes already on disk, with no download. Every arm with extra windows gets a binary control on the same windows. |
| 8 | Output arms | Sigmoid; softmax plus mixing (mixed windows excluded) | Softmax and sigmoid vs cnn_sup; one-vs-rest pair (E3b) | **Sigmoid primary; one softmax arm without mixing** (A's softmax+mix excluded mixed windows anyway, so it was really no-mix). **B's independent one-vs-rest CNNs are dropped:** they test H4, which is undecidable at this HELI power. The veto rule is tested post hoc with the sigmoid heads. |
| 9 | Mixing recipe | p = 0.3, partner OTHER/NONE, after time reversal | p = 0.3, gain −10..0 dB, VLF-matched partners | **Merged:** A's ordering, B's gain jitter and VLF matching; p = 0.6 only if 0.3 wins. |
| 10 | Missing VLF | NaN plus strata | Flag channel | **A for round one.** A flag changes the architecture and would need its own binary control. Add it only if the VLF-missing stratum differs by more than 0.10. |
| 11 | Extra features | About 10, including Doppler slope and curvature | 7-8 tonal/VLF | **B.** The probe ranks kinematics last (macro-F1 0.745), and shape features alone reach 0.958. Doppler is deferred. |
| 12 | Win rule | ≥ max(0.02, 2·SD); Holm McNemar; ≥ 4/5 folds non-negative; FA upper bound + 0.2 | +2 points; McNemar; bootstrap CI; ≥ 4/5 positive; FA inside the interval; station guard | **Merged (W).** Holm McNemar plus bootstrap carry the significance, so folds need only be non-negative. False alarms are bounded one-sided by the reference's upper bound (B's "inside the interval" would reject lower FA). B's station guard is added. |
| 13 | Reproduction tolerance | 0.02 | About 1 point | **HGB exact, CNN ≤ 0.02** (MPS non-determinism). |
| 14 | Per-class evaluation code | n/a | `target` parameter in 5 `evaluate.py` functions now | **Class-swap helper `as_target` in research code.** No shared edits while Task 18 and 20 import that code. B's parameter is deferred until after Task 20. |
| 15 | Model registry and RNG stream | n/a | `_ModelTypes`, `make_model`, `_KIND_STREAM['heli']` | **Not needed.** The runner builds models and saves no bundles, and the supplement takes every end, so there is no draw. |
| 16 | Natural-overlap relabel (B E6), history extension (B E7) | n/a | Conditional | **Deferred beyond two weeks.** They need a relabel or about 115 days of downloads and carry no headline value. |
| 17 | Rebuild levers (A E11-E13) | Stage 3 | Absent | **Kept, gated (rule R) and time-boxed** before the cutoff. 1 Hz and 40 s are out of scope. |
| 18 | PSD-ROC (sed_scores_eval) | Diagnostic | n/a | **Skipped:** it is a new dependency. Per-second AP and cross-trigger rates from `as_target` cover it. |
| 19 | Compute scaling at 5 km | About 2.2x windows | About 35% more | **A.** Windows scale with core seconds (54.1 h vs 24.6 h); B's figure counts passes. Re-time from X0. |
