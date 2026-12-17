# ACRAS research plan: PROP/JET/HELI

Date: 2026-12-02. Revised 2026-12-03 after the plan and harness review; section 11 lists every review finding and how it was resolved.

**Sources.** Three audits (data inventory, pass-level separability probe, prior art and code reading) and two experiment designs:
- **Design A** (PROP-first, E0-E15).
- **Design B** (3-type-first, E0a-E7).

**Data scope.** Every number is an aggregate over study days. eval_days and robustness_days are excluded.

**Headline.** The binary PROP CNN stays the headline. The 3-type model is research. Where the designs disagreed and which one wins each point is in section 10.

**Selection rule in one line.** Every gate, arm choice and tuning decision reads val days and val-group data only. Test folds are opened once, at the end, for a short list registered in advance (section 5, "Selection hygiene").

---

## 1. Question and hypotheses

**Primary question.** Do explicit JET and HELI targets raise pooled PROP recall at <= 1 false alarm per daytime hour? Recall is read twice: recall_core and the causal-hit recall (section 5), and a decision needs both to move. The threshold is set on val days. The comparison is against a binary model trained on the same windows with the same augmentation.

**Second question (the bar).** Which binary levers raise the same metric more cheaply? A 3-type model is worth having only if it beats them. They are also the only route to a headline change before Task 20.

**Third question (interest only).** Can a HELI or JET head be measured honestly with our data? Does a HELI head recognise helicopters, or only a few known airframes?

**Prior: expect about zero PROP gain from typed heads.**
- At the pass level, PROP-vs-JET AUC is 0.990 with three classes and 0.989 binary (same passes, features and folds). Equal pass-level AUC says nothing about the far tail that sets the threshold at 1 FA/h.
- The binary model already trains on JET/HELI windows as negatives.
- At 3 km, 86% of the CNN's false alarms were wrong_type, and JET/HELI truth intervals cover 72-74% of daytime (85-86% upper bound). The two numbers have different bases: the first counts test-slot false alarms, and test slots are centred on passes; the second is whole-daytime coverage. X1 recomputes both on val days before this prior is stated to the team.

| id | hypothesis | tested by |
|---|---|---|
| H1 | Most wrong_type rows are not acoustic confusion. They are time coincidence, co-hits or multi-pass rows. The acoustically caused excess over a time-shift null is < 10 points of FA, and removing it raises recall_core by < 0.02. (A H1-H2, B H1) | X1 |
| H2 | Explicit JET/HELI targets raise recall_core and causal recall by >= 0.02 over the matched binary model. Expected: null. (A H9, B H2) | X6, X9, X10, X13 |
| H3 | Shared-trunk sigmoid heads do at least as well as a 4-way softmax. Softmax loses on PROP passes flown with a concurrent jet. (A H10, B H3) | X11 vs X9 (dropped before the cutoff, section 8) |
| H4 | Overlap mixing is a bigger lever than the class split, for the binary model too. In training, PROP seconds never have a jet within 10 km; the test truth counts PROP passes flown during jets. Mixing is done on raw sound before hum removal (section 9). (A H5, B H5) | X2, X8, X10 |
| H5 | Up-weighting or adding OTHER windows captures whatever the typed heads would, with no new classes. (A H6) | X7, X18 |
| H6 | Score post-processing or model averaging raises recall_core by >= 0.02. (A H3-H4) | X4, X5, X3 ensemble |
| H7 | The separation is tonal and harmonic at window level too. Finer LF resolution helps most at 3-5 km, read on the audible 3-5 km stratum. (A H7, B H7) | X6, X16 |
| H8 | A 30 s window adds more than smoothing the 20 s scores does. (A H8) | X17 vs X4 |
| H9 | The HELI head recognises helicopters, not known airframes. (A H11, B H6) | X14 with its equal-data control |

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
- **Val days** hold 9-15% of the covered core seconds of every class, so val-only readouts rest on a few hundred PROP core passes.

### HELI under the R43 HELI core (3 km, no elevation cut)

- 307 airborne passes; 218 have sound (184 at Sauverny, 34 at Tannay).
- Per CV group: 44 / 57 / 44 / 35 / 38. About 6 per val group (31 on all val days), so the test side holds about 187.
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
- **VLF is all zeros from June to early August 2025** at both stations, so 17-25% of passes have no VLF. The hum-subtracted VLF columns are then exactly 0, so the existing vlf_mean/vlf_max features and the CNN input both carry "zero VLF means summer 2025".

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
- **5 km results:** the 5 km tables arrive with the R43 rerun.

### Code facts checked read-only in the task-18 worktree

1. **One wrong_type row per (event, overlapped JET/HELI pass interval +- match_tol_s).** `evaluate._match_event` skips the row only when every event second inside that interval is also inside a PROP interval. So:
   - an event that hits a PROP and spills into jet-only time counts as both a hit and a false alarm;
   - an event spanning k jets counts as k false alarms;
   - a hit is any event touching a PROP pass's 10 km arrival interval +- match_tol_s, which lasts minutes, so part of any recall gain bought by a lower threshold is chance overlap. This is why the causal-hit recall (section 5) is read beside recall_core.

   `threshold_for_far` counts both false_alarm and wrong_type rows.
2. **Truth radii.** Arrival is 10 km for JET and PROP and 5 km for HELI. The PROP core is 5 km at >= 15 deg (R43). truth_passes is purely geometric: R43's inaudible.parquet turns training PROP seconds UNSURE but leaves inaudible core passes in the test truth.
3. **PROP training labels are jet-free.** A PROP training second needs n_zone == 1, meaning no JET, UNKNOWN or OTHER within 10 km. Training never sees PROP together with a jet.
4. **Stored OTHER windows are drawn uniformly.** The quota is 2 x PROP per station-week (`_build_week`), so stored HELI windows exist only where the draw happened to land. Count them after the R43 build.
5. **Typed targets come from the label geometry, without a rebuild.** Windows carry station, ts (window end) and label. Per-second class presence (PROP, JET, HELI) is recomputed from the same tracks, pass classes, temperature and delay that labels use (`labels.load_day_inputs`, `classes_from_passes`, `apparent_geometry`, the prop_core/other_core rows of `labels._grid_rows`). It is multi-label and counts every airborne aircraft in its class core, not only the nearest.
6. **The HGB baseline is deterministic.** `BaselineModel` seeds from the module-level CFG and early-stops on a given X_val, so the harness check can require an exact match.
7. **Run time.** Windows scale with core seconds (2.2 times at 5 km against 3 km). Expect about 1.2-1.5 h per 5-fold CNN run and 0.8 h for HGB. Re-time from X0. The first typed run also builds the presence cache once (re-time it).

---

## 3. Models to train

All CNNs share these settings:
- the same `_Net` trunk, `_inputs` and `rotate_azimuth` (spec 6.7: no absolute bearing);
- time-reversed training copies (R40);
- early stopping on val PROP AP;
- `predict_proba` returns P(PROP), so the unchanged headline path scores every model.

| id | model | why | reference |
|---|---|---|---|
| M0 | Binary CNN (current), seeds 0-4 | Headline reference, seed noise floor S (5 seeds), and a seed-ensemble arm | none |
| M1 | Binary HGB, 20 current features | Reference. Deterministic, so it gives an exact harness check. Partner for averaging. Never changed (it must reproduce cv_baseline.csv). | none |
| M2 | Binary HGB + 8 bearing-free tonal/VLF features: 35-200 Hz strongest-line prominence and frequency, harmonic spacing and strength, flatness, VLF-over-LF level, VLF tonality, VLF peak frequency. Every VLF column, the existing vlf_mean/vlf_max included, is NaN when the window's VLF block is missing (all exactly 0). | Tests the probe's features at window level. Control for M3. | M1 |
| M3 | 4-class HGB (NONE/PROP/JET/HELI) on M2's features. Built to differ from its binary partner in the objective only (below). | Cheapest clean test of classes against features. | M2 |
| M4 | Binary CNN, OTHER windows weighted x3 in the BCE loss | Binary alternative to a JET class. If jet sound causes false alarms, weighting jets should catch it. | M0 |
| M5 | Binary CNN + training-only overlap mixing **on raw sound** (section 9): needs a scratch build of mixed training windows | Supplies the missing PROP+jet training case. Matched control for M6 with mixing. | M0 |
| M6 | Typed CNN: shared trunk, 3 sigmoid heads (PROP/JET/HELI; background = 0,0,0), balanced sampler, with and without mixing (mixing: raw path, as M5) | Primary typed model. Polyphonic SED prior art favours multi-label outputs. | M0 (no mixing), M5 (mixing) |
| M7 | Typed CNN: 4-way softmax, no mixing, inverse-sqrt class weights with logit adjustment | Prior art predicts it loses during overlaps. Run once to show it. | M6 no-mix |
| M8 | Binary CNN on stored + HELI-supplement windows (cnn_sup) | Matched control for M6 trained with the supplement, so extra data cannot pass for a class effect. | none |
| M9 | M6 with the test group's HELI airframes purged from training and val | HELI generalisation to unseen airframes | M9c |
| M9c | M6 with as many HELI windows purged per group as M9 purges, drawn from airframes **not** in the test group | Equal-data control, so "unseen" is not confounded with "less HELI data" | M6 with supplement |

### Typed targets (both typed models)

- Per window end: a bool (PROP, JET, HELI) presence vector, multi-label, from the label geometry (section 2, code fact 5). PROP = an airborne PROP within core_km["PROP"] at >= 15 deg; JET within core_km["JET"]; HELI within core_km["HELI"]; aircraft on the ground never count.
- The presence is cached per station-day in a scratch directory (default results/research/presence/<data fingerprint>/), never under data/.
- **Label-consistency guard.** A PROP window must have PROP and no JET/HELI; an OTHER window JET or HELI and no PROP; a NONE window none of them. Any disagreement raises, naming the station-day: windows and labels, tracks or passes come from different builds.

### M3 against M1/M2: what differs

- **Same as the binary HGB:** features and the all-NaN column fill; every window is kept (no window is dropped for lack of a typed class); the training weights are the binary balanced PROP-vs-rest weights, so a JET or HELI window weighs what a binary negative weighs (pre-registered: no per-class up-weighting); early stopping is sklearn's rule (10 iterations, tol 1e-7) applied to the **PROP-vs-rest** validation log-loss under the binary balanced val weights; the seed.
- **Single class per window:** PROP > HELI > JET > NONE (a JET+HELI window is HELI, the scarcer class), pre-registered.
- **Differs:** the multinomial loss (one tree per class and iteration). The stop is found on a 300-iteration fit and the model is refit to that length (the same trees: nothing is subsampled).
- **Checked:** with NONE and PROP windows only, M3 reproduces M1 exactly (unit test and an end-to-end run on the tiny study). M3 - M2 is therefore the class effect, and rule T reads it.

### Typed CNN settings (pre-registered before X9; recorded in every run's output)

- **Loss:** sum over heads of head weight x mean BCE. **Head weights: PROP 1.0, JET 0.5, HELI 0.5.**
- **Sampler:** batches drawn with replacement (WeightedRandomSampler equivalent, len(train) draws per epoch) for an expected mix of **NONE 2 : PROP 1 : JET 1 : HELI 0.5** by the single class above.
- **pos_weight:** per head, negatives / positives under the sampled mix, **capped at 20**.
- The PROP head's target is the binary label, so with head weights (1, 0, 0) and no sampler the typed CNN trains exactly as M0 (unit test).
- Per-head training loss is logged per epoch. Early stopping stays on val PROP AP; the JET and HELI heads are not early-stopped on their own metric (interest only).
- **PROP score:** the pre-registered PROP score is P(PROP) as is.
- **Secondary PROP rules, chosen on val only, with a multiplicity note:**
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

Every "change in recall" below is read on val days during the programme (W-screen) and on test folds only for the registered short list at the end (W-final). Section 8 cuts the matrix to what fits before the cutoff.

| id | change vs current | metric | cost h | download? | depends on |
|---|---|---|---|---|---|
| **Stage 0: one instrumented run, then analysis from the cache** | | | | | |
| X0 | Scratch runner repeats run_cv for M0 (seed 0) and M1 and caches per-second val-day and test-slot scores, truth and thresholds, with git SHA and data fingerprint | Reproduces the R43 cv_cnn.csv / cv_baseline.csv (Gate 0b) | 2.2 | no | R43 rerun finished and stable |
| X1 | No training, **val days only**. False-alarm attribution: split rows into co-hit / pure / multi-pass; local time-shift null (section 6, G1); false alarms per hour in JET / HELI core seconds against empty sky; oracle ceilings U (generous, over arrival intervals), C (causal) and E (excess over null); the section-1 prior recomputed | Excess wrong_type share with 95% interval; rate ratio (Poisson CI); change in val recall_core and causal recall at re-chosen thresholds | 0.5 | no | X0 |
| X2 | No training, **val days only**. Missed core PROP passes, stratified | Recall_core, causal and audible-only recall (Wilson) and share of misses by: concurrent JET/HELI within 5 km and +-60 s; band (<= 3 or 3-5 km); station; season; type group (PC12, DH8D/AT7x, piston singles, other); elevation bin; VLF-missing period | 0.3 | no | X0 |
| X3 | M0 with seeds 1-4; seed-mean probability | Seed SD (S = 2 x SD, 4 df); pass-level discordance; ensemble change in recall; the MDE recomputed from discordance | 4.8 | no | X0 |
| X4 | Score transforms applied before events_from_scores: trailing mean 3/5/10 s, trailing median 5 s, hysteresis (delta logit 1, 2), minimum duration 5/8 s (causal since 2026-12-03: the min of the last k seconds, because spec 6.7 wants no future data, offline or live), centred mean 5/11 s (latency ablation only). event_merge_s, event_min_s and match_tol_s stay frozen. Selection on val days. | Change in recall per config; the val-selected config; check at match_tol_s = 5 | 1.0 | no | X0 |
| X5 | Average CNN and HGB scores (mean probability, mean logit, rank); selection on val days | Change in recall against the CNN alone, with and without the X4 winner | 0.2 | no | X0, X4 |
| **Stage 1: training, no window rebuild (except the mixed-window build)** | | | | | |
| X6 | M2 and M3; typed targets from the label geometry | M3 - M2 and M2 - M1 change in recall; 4x4 window confusion; per-class AP; permutation importance; per station and type | 2.0 + presence cache | no | X0 |
| X7 | M4 (OTHER weight x3) | Change in recall vs X0; false-alarm composition | 1.2 | no | X1 (Gate 1 not "dead"), X3 |
| X8 | M5 (binary + raw-level mixing, p = 0.3) | Change in recall vs X0; overlapped vs isolated stratum | 1.5 build + 1.2 train, after about 1 day of code | no | X2 (rule M), X3 |
| X9 | M6 sigmoid, no mixing, stored windows, pre-registered sampler and head weights | Change in recall vs X9c (heads) and vs X0 (total); concurrent-jet stratum; veto rule; per-class diagnostics | 1.3 | no | X1 (Gate 1), X3, X6 |
| X9c | Matched control for the sampler confound: the typed CNN of X9 with the same sampler and draw but head_weights (1, 0, 0), so only the PROP head's loss is trained (`x9c_cnn3_prop_only`) | The part of X9 - X0 owed to the sampler, not the JET/HELI targets | 1.3 | no | X6 |
| X10 | M6 sigmoid + raw-level mixing (reuses X8's mixed windows) | Change in recall vs X8 (effect of the heads) and vs X0 (total) | 1.3 | no | X8, X9 |
| X11 | M7 softmax, no mixing | Change in recall vs X9 and X0; concurrent-jet stratum | 1.3 | no | X9 |
| **Stage 2: HELI/JET heads (interest only; PROP must not drop)** | | | | | |
| X12 | HELI supplement from sound already on disk: every OTHER end with HELI present, stride 5 s, no quota, written to a scratch windows directory, deduplicated by (station, ts) | HELI windows and passes per group and station; HELI:PROP window ratio; share in the VLF-missing period | 0.5 | no | X6 |
| X13 | M8 (cnn_sup) and the best M6 arm, both trained on stored + supplement windows | PROP change in recall vs M8; HELI pass recall (3 km, no cut) at an FA-only per-class threshold, recall_core and causal, with a chance-hit rate; JET per-second AP; confusion matrices | 2.5 | no | X10, X12 |
| X14 | M9 (airframe-purged HELI) and its control M9c | HELI recall on unseen vs seen airframes (airframe bootstrap), M9 against M9c; test-side n about 187; PROP unchanged | 2.4 | no | X13 |
| X15 | Download the 89 uncovered HELI passes within 3 km (no cut) into a fresh data root with no symlinks, then rerun X12-X14 | As X13/X14 on about 307 HELI passes. PROP is compared on the original slot set only. | 1.5 + 4.2 | **yes**: 23.5 h of sound, 0.08 GB, 89 requests with the owner's key | X14, rule DL |
| **Stage 3: rebuild levers in a scratch data root (binary; dropped before the cutoff, section 8)** | | | | | |
| X16 | lf_bin_hz 5 -> 2 (307 LF + 40 VLF columns); M0 and M2 | Change in recall vs X0 and vs X6's M2; audible 3-5 km band | 3.9 | no | X3, X6, rule R |
| X17 | window_s 20 -> 30 | Change in recall vs X0 and vs X0 + the X4 winner | 2.8 | no | X3, X4, rule R |
| X18 | other_pos_ratio 2 -> 6 (NONE quota unchanged) | Change in recall vs X0 and X7; false-alarm composition | 2.7 | no | X1, X7, rule R |
| X19 | 3-seed re-run of the registered winner (not an independent confirmation: same folds and slots) | W-final against the 3-seed reference (X0 + X3) | 4.5 | no | W-final |

**Budget.**

| stage | laptop hours |
|---|---|
| Stage 0 | 9.0 (X3 at 5 seeds) |
| Stage 1 | 5.8-7.3 for X6 + X9 + X9c + one binary lever (X7, or X8 with its 1.5 h build); 11.1 for all of it |
| Stage 2 | 5.4 (11.1 with X15) |
| Stage 3 | 9.4 |
| X19 | 4.5 |

- **Decisive core:** stage 0 plus X6, about 11 h.
- **Everything:** about 44 h if every gate opens; section 8 keeps about 20-26 h.
- **Downloads:** only X15 downloads anything.

---

## 5. Evaluation protocol

### Folds

- Use the 5 R38 week groups and `fold_split` unchanged: per fold, 3 training groups, 1 val group and 1 test group.
- Noise maps come from training groups only (`_fold_maps`).
- Time-reversed copies, mixing and the HELI supplement apply to training windows of that fold's training groups only. Mixing partners come from the same week group as the window they are mixed into, so a mixed window never carries sound of another group. Val and test windows are never mixed.

### Thresholds

- **PROP:** per fold, `threshold_for_far` on the val group's continuous val days, for <= 1.0 false alarm (false_alarm + wrong_type) per daytime hour.
- **Per-class heads (typed models only):** FA-only thresholds on the same val days. Take the lowest threshold at which head events matched to no pass of that class (false alarms + cross-triggers) stay <= 1 per daytime hour. No HELI positives are needed, which matters because there are about 6 per val group. A head with no training positives in a fold gets NaN rows, never a threshold.

### Recall metrics (both read for every decision)

- **recall_core:** pooled recall of scorable R43 core PROP passes (airborne, <= 5 km, >= 15 deg at CPA), a hit being any event that touches the pass's arrival interval +- match_tol_s (the headline definition, unchanged).
- **Causal-hit recall:** the same passes, a hit being an event that **overlaps [CPA_sound - 15 s, CPA_sound + window_s + 15 s]**, CPA_sound being the sound-arrival time of closest approach (minimum slant range, from the same apparent geometry as the truth). Scores are stamped at the window end, so a pass's score peaks between CPA_sound and CPA_sound + window_s, hence the window. It is an overlap test, not an argmax of the peak, so ties on saturated plateaus cannot move a hit. The 15 s tolerance is checked on the X0 val caches (hit rate against the width of the tolerance, and the position of the peaks relative to CPA_sound) before it is pre-registered. Research code adds this column beside truth_passes; evaluate.py is unchanged. No code helper exists yet: it is built with the X1 tools (section 9), with a test.
- **Chance-hit rate:** per arm, the share of core passes "hit" by the arm's events after the local time shift of the G1 null, for both definitions, for PROP and for HELI. Reported beside every recall.
- **Rule:** a decision that rests on a PROP recall change (W, T, M, R, V, the X4/X5 selection) needs the change to hold on **both** recall_core and causal recall. Rules V and H use the causal version.
- **Audible-only recall (secondary):** recall_core and causal recall with the core passes that inaudible.parquet marks inaudible (station, aircraft, overlapping core seconds) removed from the truth. Reported in every table and paired comparison, because geometric truth keeps inaudible 3-5 km passes as misses for every arm. H7 and rule R's 3-5 km gap read the audible stratum.

### Headline metric

- **Definition:** pooled recall_core and causal recall on test-group slots (kinds prop, other, none), at the val threshold.
- **How it is reported:**
  - 5-fold mean +- std;
  - pooled, with a Wilson 95% interval;
  - next to pooled test FA/h, all hours and daytime only, with Poisson 95% intervals;
  - with the false-alarm composition: false_alarm; wrong_type split into co-hit, pure and multi-pass; untracked;
  - with the audible-only recall and the chance-hit rate.

### Selection hygiene

- **Val only during the programme.** Every gate (G1, G1b, M, R), every arm choice, the X4/X5 selection, every grid, mixing p, class weight and sampler ratio is computed from val days and val-group data only. Analysis code reads `val_*` caches; the runner writes `test_*` caches, which stay unopened. This is enforced in code: for every arm except X0 (whose test rows gate G0b) the default `results/research/<name>.csv` and the logs carry val-side summaries only, and the test-fold summaries go to `results/research/sealed/<name>.csv`. Reading or printing them needs the explicit `--unseal` flag (`read_sealed(..., unseal=True)`), used only at W-final, after the short list is committed.
- **W-screen (val).** An arm goes on to the short list if, on pooled val-day passes over the 5 folds, both recall_core and causal recall rise by >= 0.01 against its reference, val FA/h stays <= 1 by construction, and no station loses more than 0.03. Val holds a few hundred core passes, so this screen is deliberately lenient; it ranks, it does not confirm.
- **Short list.** At most 3 arms with their references, chosen by val gain and written into this document (a commit) before any test cache is read.
- **W-final (test, once).** The short list is read on test folds once, with a Holm correction across the listed comparisons (bootstrap p-values, section "Statistics"). Requiring both recall definitions is an intersection test and needs no further correction. Nothing is tuned after the readout.
- **Independence.** X19 re-runs the same folds and slots with more seeds; it is not an independent confirmation. The only independent test is the Task 20 evaluation, which research never touches.
- Secondary PROP rules carry a multiplicity note.

### Statistics

- **Cluster bootstrap, two levels.** Resample study weeks with replacement, then flights within each drawn week with replacement. A flight is one aircraft's passage, and both stations' passes of it stay together (they are not independent).
- **Threshold noise.** In every replicate, each arm's threshold is re-chosen with `threshold_for_far` on the resampled val-day weeks of each fold's val group (about 5 val days per group, about +-8% Poisson in the FA count), then recall is recomputed at that threshold. Cheap from the cache: events per threshold candidate are computed once.
- 2,000 replicates; percentile 95% CI of the paired change in pooled recall (both definitions) and a two-sided bootstrap p-value for Holm.
- **McNemar** (exact binomial on discordant passes) is reported as descriptive only: passes are clustered by flight, airframe (PC12 52%) and week, so its p-values are anti-conservative.
- **Seed noise S** = 2 x SD over 5 seeds (X3, 4 df). If X3 is cut short, the bootstrap CI alone carries the decision and S is not used.
- **MDE.** With clustering the paired test MDE is likely 0.025-0.03, not 0.015-0.02. Recompute it from X0 + X3 discordance before reading G1. A val-only paired MDE on a few hundred passes is about 0.05, which is why W-screen ranks rather than decides.

### Paired comparison

Every arm is compared with its named reference on the same folds, the same slots and the same scorable core passes:
- the two-level cluster bootstrap CI and p-value above, for recall_core and causal recall;
- McNemar, descriptive;
- the per-fold change.

The test-slot set is frozen. New slots from X15 never enter a PROP comparison. A paired recall-vs-FA/h curve over 0.25-2 FA/h is a diagnostic only, never a selection tool, and on test slots only for the short list.

### Strata

Strata for every arm:
- band (<= 3, 3-5 km), and the audible-only 3-5 km band;
- station;
- season;
- concurrent JET/HELI within 5 km and +-60 s;
- type group;
- elevation bin;
- VLF-missing period (June to early August 2025), for the CNN arms too (their input is exactly 0 there).

### Per-class event metrics (typed models; interest only)

- **HELI:**
  - pass recall in the 3 km core with no elevation cut (any elevation, below the station too), plus the >= 15 deg subset;
  - recall_core and causal recall, each with its chance-hit rate (long hovering intervals and 27% mixed seconds make chance overlap likely);
  - pooled with Wilson and airframe-cluster bootstrap intervals;
  - per station and per type (EC45 against the rest);
  - seen against unseen airframes (X14), against the equal-data control.
- **JET:**
  - per-second (segment) AP and F1 in the 5 km core, plus pass recall.
  - Event-level JET FA/h is reported but flagged as degenerate, because JET truth covers about 72% of daytime.
- **Per-class one-vs-rest window AP** for every typed model.

### Confusion

- **(a) Window level:** pooled 4x4 (NONE/PROP/JET/HELI) on val windows at the per-class thresholds, as counts and row-normalised. Sigmoid models get extra "none" and "multi" columns. The HGB uses argmax.
- **(b) Pass level:** true-class core pass against {PROP event, JET event, HELI event, missed, several}.
- **(c) Per-head false alarms:** false_alarm, cross-trigger by class, and untracked.

### Intervals and power

| quantity | interval | power |
|---|---|---|
| PROP recall | Wilson | About 2,300-2,600 pooled test core passes; half-width about +-0.012 at recall 0.9; paired test MDE about 0.025-0.03 with clustering (recompute from X0 + X3); val-only about 0.05 |
| FA/h | Poisson | |
| Paired changes | two-level cluster bootstrap with threshold re-choice | |
| HELI | airframe-cluster bootstrap | about 187 test-side passes (31 more on val days): about +-0.05 pooled at recall 0.8, +-0.12 per fold, +-0.28 if outcomes follow the airframe (effective n about 7); minimum detectable difference 0.15-0.2 |

Fold mean +- std is reported but never used for a decision.

### Provenance

- Every result row and every fold cache (provenance.json) carries the code's git SHA (with "-dirty" for uncommitted edits), a data fingerprint (path, size and mtime of every labels and windows file, inaudible.parquet and calibration.json) and the model's pre-registered settings.
- The runner refuses to merge fold rows that differ in any of them, and fails a fold if the fingerprint changes while it runs.
- Record the SHA behind the R43 cv_*.csv. G0b compares only against tables written from that SHA and the same fingerprint; rebase the research branch onto it first.

### Never done

- Score eval or robustness days. `score_slots` raises on overlap, and supplement and download planning run `assert_not_eval`.
- Choose anything on test folds, or open a test cache before the short list is registered.
- Add a typed kind to `cv.FINAL_KINDS`.

---

## 6. Decision rules

### Start gates

- **G0 (start).** No research compute until three things hold:
  - the R43 rerun has finished (about 03:00 on Thu 3 Dec), and labels, noise maps, inaudible.parquet, calibration.json and windows have not changed for an hour (the data fingerprint is stable);
  - the 5 km cv_cnn.csv and cv_baseline.csv exist, with their SHA recorded;
  - research jobs will not run alongside the team's Task 18 jobs on the same laptop.
- **G0b (harness).** X0's HGB must reproduce cv_baseline.csv exactly: the same per-fold thresholds and counts. X0's CNN must agree within |change in pooled recall_core| <= 0.02, with fold thresholds of the same order. Otherwise fix the harness; nothing downstream is trusted until then.

### G1: after X1 (val days only)

**Null.** False-alarm events of each val day are shifted locally: each event start moves by a random offset of +-2 to 30 min, redrawn until the shifted event lies wholly inside daytime [06:00, 22:00) UTC of the same day and inside scored seconds; 200 repeats. This keeps the diurnal jet rate (a whole-day circular shift would move daytime false alarms into night hours with almost no jets and overstate E). The cross-check redraws each event at a uniform start within the same UTC hour of day, on any scored val day of its station (built that way rather than as a permutation of starts: permuting the starts of same-hour events leaves the set of start positions unchanged, so the counts would move only through event lengths).

Three ceilings, all on val days with the threshold re-chosen on val days:
- **U (upper bound):** remove every false alarm overlapping a JET (10 km) or HELI (5 km) **arrival interval** +- match_tol_s. These are the intervals that make rows wrong_type, so U bounds what any veto can remove. U_core (the 5 km JET / 3 km HELI core +- 10 s version) is reported beside it.
- **E (expected):** remove only the excess-over-null share of pure wrong_type rows, averaged over 50 random draws.
- **C (causal):** remove false alarms that overlap [CPA_sound - 15 s, CPA_sound + window_s + 15 s] of a JET/HELI sound-arrival CPA at <= 5 km (the same window as the causal hit). Reported beside U and E; not part of the gate.

Each ceiling is the change in val recall_core and causal recall; a verdict needs both. Let S = 2 x the X3 seed SD.

| condition | verdict | what runs |
|---|---|---|
| U < 0.02 | Dead: typed heads cannot raise PROP recall | Skip X7 and X9-X11 for headline purposes. X6 still runs (cheap; also tests features). If the team wants JET/HELI numbers, run one X9 as interest only. |
| U >= 0.02 and E < max(0.02, S) | Null expected (pre-registered) | Run X9. X10 only if X8 ran. No HELI download. |
| E >= max(0.02, S) | Open | Stage 1 as section 8 allows; stage 2 as interest. |

### G1b: a property of the metric

If co-hit plus multi-pass rows are more than 30% of the wrong_type rows on val days, tell the team. No model can remove those rows. Changing `match_events` would need a separate ruling and is out of scope here.

### W: win rule (every arm against its named reference)

- **W-screen (val, during the programme):** section 5, "Selection hygiene". An arm that fails is dropped and not tuned further.
- **W-final (test, once, short list only).** All six must hold, on recall_core **and** causal recall:
  1. Pooled change >= max(0.02, S).
  2. Holm-corrected bootstrap p < 0.05 across the short list.
  3. The two-level cluster bootstrap 95% CI (threshold re-chosen per replicate) excludes 0.
  4. The change is >= 0 in at least 4 of 5 folds.
  5. Pooled test FA/h, all hours and daytime, is no higher than the reference's Poisson 95% upper bound.
  6. No station loses more than 0.03.

### Rules for typed heads

- **T (typed heads).** A typed model counts only if it passes W against the binary model with identical windows and augmentation:
  - X9 against X9c (the same typed CNN and sampler with the PROP loss alone), so the sampler is not credited to the heads; X9 against X0 is reported beside it;
  - X10 against X8;
  - X13 against cnn_sup;
  - for HGB, M3 against M2 (M3 differs from its binary partner in the objective only, section 3).

  Beating X0 with mixing on is a mixing effect, not a class effect. If M3 - M2 <= -0.02 on val, drop X11.
- **S (softmax).** Sigmoid is the default. Softmax is ruled out if it fails to beat X9 under W-screen, and H3 is confirmed if it loses >= 0.03 against X9 on the concurrent-jet stratum.
- **V (veto).** The post-hoc veto rule is rejected if it lowers causal PROP recall on the concurrent-jet stratum by >= 0.02 (val). recall_core alone would count a jet-fired event as a PROP hit and punish a veto for dropping it.

### Rules for binary levers

- **M (mixing priority).** X8 runs first among the binary levers if X2 (val days) shows both:
  - overlapped core passes with recall (both definitions) >= 0.05 below isolated ones;
  - overlapped passes making up >= 15% of misses.

  X8 needs the raw-level mixing path (about 1 day of code and a 1.5 h build) before it can run. If X8 passes W-final, it goes to the team as a headline candidate for a ruling, whatever happens to the typed arms.
- **P (post-processing).** Adopt the X4 winner (selected on val) only if it passes W-final and its gain holds at match_tol_s = 5. Once adopted, apply it identically to every later arm and its reference.
- **R (rebuilds).** Stage 3 is dropped before the cutoff (section 8). After it, as report material only:
  - **X18:** only if X7 wins or comes within 0.01, or X1's JET-core false-alarm rate ratio is >= 3.
  - **X16:** only if M2 beats M1 under W-screen, or X2 shows an audible 3-5 km recall gap of >= 0.05.
  - **X17:** read against X0 + the X4 winner. If smoothing already gives the gain, the longer window is redundant.
  - 1 Hz LF and 40 s windows are outside this two-week window.

### HELI and downloads

- **H (HELI claims).** HELI results are descriptive and use causal recall with its chance-hit rate. Paired HELI differences under 0.15 are declared not detectable. A HELI detector is claimed only if all hold:
  - X14's unseen-airframe HELI recall has an airframe-bootstrap lower bound >= 0.5;
  - it is within 0.2 of the seen-airframe recall;
  - it is within 0.2 of the equal-data control M9c, so the drop is not just less HELI data.

  Otherwise the head is labelled "airframe recognition, not established" and is not passed to the other teams as evidence.
- **DL (download).** X15 runs only if all of the following hold:
  - G1 is open, or the team explicitly asks for HELI numbers;
  - X14's unseen-airframe HELI recall, read on **val days only** (the sealed test caches stay closed), is >= 0.6 with an interval wider than 0.4, or the team asks for it;
  - the sound goes into a fresh data root with no symlinks to data/ (section 7);
  - the headline is already frozen.

  X15 must not lower PROP recall by more than S. Never download JET or 3-5 km HELI. Extending the flight history is out of scope.

### Stopping and headline changes

- **STOP.** If two consecutive stages produce no W-screen pass, stop. The R43 binary CNN stays the headline, and the null result is written up with its intervals.
- **HC (headline change).** Two things are needed:
  - the arm passes W-final, and X19 (its 3-seed re-run on the same folds) agrees; gains from separately won levers are not assumed to add up;
  - a team ruling (R44 or later) before the train-final cutoff, proposed as Wed 9 Dec end of day. Pin it to the team's actual train-final date now.

  After the cutoff, every result is report material only. The only independent check of a headline change is Task 20.
- **SEL (selection hygiene).** Section 5. Everything is written down before the run and chosen on val only.

---

## 7. Risks and threats to validity

### Leakage and selection

- **HELI airframes cross folds.** The top airframe is 34% of HELI passes, and 75% of covered HELI passes come from airframes seen in 3 or more groups. Week-grouped CV therefore measures known airframes; X14 with its equal-data control is the only generalisation test. PROP is milder: PC12 is 52% of passes but there are 367 airframes. Report per type.
- **Label and window builds must match.** Typed targets are recomputed from the label geometry, and the label-consistency guard raises on any window whose stored label disagrees with them.
- **Data in flux.** Results carry the git SHA and data fingerprint; mismatched rows never merge, and a fold fails if the data changes under it.
- **The supplement can duplicate stored windows.** Supplement windows are deduplicated by (station, ts) and taken from training groups only.
- **The val group is used for early stopping, the threshold and every selection.** Selection on val is biased in the same direction for every arm, and the test readout is done once for a registered short list. For HELI (about 6 val passes per group) the HELI thresholds are FA-only.
- **Both stations hear the same flights** (3.7 km apart). Week grouping keeps both stations of a flight in the same group, and the bootstrap resamples them together.
- **Eval and robustness days** are guarded by `score_slots` and `assert_not_eval`.

### Label noise at 3-5 km

- **R43 moved the PROP/JET core to 5 km.** The probe holds AUC 0.982 against 0.989, but the strict end of the ROC degrades, and the 1% point rests on about 3 jets.
- **Audibility marking (R43) covers training only.** Inaudible 3-5 km core passes stay in the test truth as misses for every arm, which dilutes paired effects and biases H7 toward a null. Every table and paired comparison therefore carries the audible-only recall, and H7 reads the audible 3-5 km stratum. Report the <= 3 and 3-5 km bands separately everywhere.
- **Typed targets are multi-label and geometric.** A window with a JET and a HELI in their cores is both for the CNN; the 4-class HGB calls it HELI (pre-registered precedence). Aircraft on the ground never count.
- **UNKNOWN (0.7%)** becomes UNSURE.

### HELI power

- 218 passes now (about 187 test-side; 307 after X15), 34 of them at Tannay. The minimum detectable difference is 0.15-0.2.
- Tannay HELI numbers give no evidence on their own.
- HELI never drives a headline decision.

### Station and season shift

- Class presence is tied to station: Tannay has 81% of JET, Sauverny 81% of HELI.
- Tannay's background is about 7 dB louder (20-24 dB at the band edges), which masks the quiet HELI signature most.
- Without absolute bearing, a station's noise floor could still stand in for class. Every arm is reported per station, and W(6) blocks one-station wins.
- VLF is zero from June to early August 2025, so a model can learn "zero VLF means summer 2025". The research HGB arms (M2, M3) set every VLF column, vlf_mean/vlf_max included, to NaN there; M1 is left as the headline built it. The CNN input is exactly 0 there, and every CNN arm reports recall inside and outside that period.

### Overlap of sources

- Mixed seconds: 15% of PROP, 7% of JET and 27% of HELI core seconds.
- Training labels make PROP seconds jet-free, while the test truth counts PROP passes flown during jets.
- **Mixing must happen on raw linear power, before hum removal** (section 9). The stored spectrum is dB minus a past-only running median, so about half its bins are below 0 dB; a power sum of those hum-relative values gives NaN or -inf, or makes two background windows quieter than either. Raw mixing is always finite, never quieter than the target, and `preprocess` then re-estimates the hum of the mixed scene. It is still an approximation of a two-source scene (summed, gain-thinned, rotated direction histograms). p and gain are ablated, and the false-alarm clause of W catches unrealistic mixtures.
- Natural-overlap windows (B E6) are deferred.
- Sources not in ADS-B make every overlap share a lower bound.
- A softmax cannot represent overlap; this is H3.

### Metric structure

- wrong_type rows are written per (event, pass), including co-hits and multi-pass events.
- A hit is any event touching a minutes-long arrival interval, so lower thresholds buy chance hits. Causal-hit recall and the chance-hit rate are read beside recall_core.
- Test slots are biased toward passes, so attribution is read on val days, where the threshold binds.
- JET truth covers about 72% of daytime, so event-level JET metrics are degenerate.

### Multiplicity

- There are about 20 arms. Grids are pre-registered, selection is val-only, at most 3 arms reach the test readout, Holm is applied across them, and both recall definitions must agree.
- MPS seed noise can exceed small gains; S (5 seeds) scales the win bar.

### Operations

- **The live pipeline imports the task-18 worktree.** All code goes in the research branch and worktree.
- **Scratch data roots never symlink data/.** A symlinked raw/ or interim/ is writable: a download or any other writer in the scratch root writes into the shared data/. Each scratch root (mixed windows, stage 3, X15) gets its own copies: APFS copy-on-write clones (`cp -cR`, no extra disk, writes never reach data/) of the raw/ and interim/ files it reads, or a fresh root (X15). Every research write path is asserted to resolve outside data/ (the presence cache already checks this).
- **`build_dataset._remove_stale` deletes files under its own `processed/windows`.** Rebuilds therefore only ever run with a scratch data root and never point at data/processed.
- **`features.N_LF` and `_BANDS` are fixed at import time.** For X16, patch `acras_v1.config.CFG` before importing any other acras module, and assert N_LF.
- **Compute contention.** Research shares the laptop's MPS and CPU with Task 18 from Tue 8 Dec.
- **Compute estimates are extrapolated.** Re-time them from X0.

### Data handling

- Score caches, presence caches and scratch windows stay local and are reported only as aggregates.
- They are deleted at research freeze.
- X15 downloads run one request at a time with the owner's key, on study days only.

---

## 8. Sequencing (3-17 Dec)

The R43 rerun ends about 03:00 on Thu 3 Dec, and Task 20 runs 13-17 Dec. Most of the analysis tooling is not built yet (section 9), so coding takes days, not a night. Scope before the cutoff: **X0 -> X3 -> val-only X1/X2 -> X6 (with M2) -> X9 (with the sampler) and its control X9c -> at most one binary lever**. Stage 3 and X11 are dropped before the cutoff; X15 does not fit before the freeze.

| day | research | gate or deliverable |
|---|---|---|
| Wed 2 Dec (night) | R43 5 km rerun runs until about 03:00. Harness review fixes land in the research branch. No reads of in-flux files. | Tests green |
| Thu 3 Dec | From about 03:00: wait for an hour of stable fingerprint, record the SHA behind the R43 cv_*.csv, rebase the research branch onto it. Check G0. Morning: X0 HGB (0.8 h), X0 CNN (1.4 h). While X0 runs: write the X1 tools (match_tagged, local-shift null, U/C/E), the causal-hit column and recall, the audible-only truth filter, paired_stats (two-level bootstrap with threshold re-choice). Overnight: X3, seeds 1-4 (about 5 h). | G0, G0b |
| Fri 4 Dec | X1 and X2 on val caches (about 1 h). Read G1 (U, E, S), G1b and rule M, and send the team a one-page note with the val-day prior. Write the M2 features. X6 (M2 + M3, about 2 h plus the first presence-cache build). Overnight: X9 if G1 is not dead, else the binary lever. | G1, G1b, rule M |
| Sat 5 Dec | Write X4/X5 and read them on val caches. Choose the one binary lever on val evidence: X7 (cheap), or X8 if rule M fired (then write the raw-level mixing path, about a day). | |
| Sun 6 Dec | Overnight Sat-Sun or Sun: the lever (X7 1.2 h, or the mixed-window build 1.5 h + X8 1.2 h). X10 only if X8 and X9 both ran and the laptop is free. | |
| Mon 7 Dec | W-screen readout on val. Register the short list (at most 3 arms with references) in this document, as a commit, before any test cache is opened. | W-screen, short list |
| Tue 8 Dec | Task 18 work starts; research compute only when the laptop is idle. W-final: the short list read once on test caches (minutes). | W-final |
| Wed 9 Dec | Overnight Tue-Wed if idle: X19 (4.5 h) for a W-final winner. Team ruling by the train-final cutoff (proposed end of day; pin the team's actual date). | HC |
| Thu 10 - Fri 11 Dec | Interest stage if compute allows: X12, X13, X14 with M9c. Per-class tables. | Rules H |
| Sat 12 Dec | Research freeze. Aggregate tables and figures for a report appendix (CV only). Delete caches and scratch windows. | |
| 13-17 Dec | Task 20. No research compute. Research models are never scored on eval or robustness days. | |

---

## 9. Code changes

**Where.** The research branch `aaduval/research/three-type` and its worktree. Nothing is edited in task-18. During these two weeks no existing module under src/acras_v1 changes; all research code is new code under `src/acras_v1/research/`, with tests under `tests/v1/research/` (synthetic data only).

### Built (review fixes included)

- **`research/run.py`** (`python -m acras_v1.research.run --exp <id> --folds ...`)
  - Repeats `cv._run_folds` / `_fit_bundle` call for call, for every head of a model, with an injected model factory (`EXPERIMENTS`: x0_hgb, x0_cnn, x6_hgb4, x9_cnn3; --seed for X3).
  - Caches per fold the per-second val and test scores of every head, each head's truth view and a provenance.json; writes results/research/{name}.csv.
  - Reads P(PROP) by class name, never by column position, and checks per slot that the PROP column is exactly what the headline path scored.
  - A head with no training positives in a fold gets NaN rows.
  - Rows carry git SHA, data fingerprint and settings; mismatched rows never merge; a fold fails if the data changes while it runs.
- **`research/targets.py`**
  - `typed_targets(ws, cfg, cache_dir)`: bool [n, 3] multi-label class presence at each window end, from the label geometry, cached per station-day outside data/, with the label-consistency guard.
  - `single_class`: PROP > HELI > JET > NONE, for the 4-class HGB and the sampler.
  - `as_target(passes, cfg, target)`: per-class event metrics without editing `evaluate.py`. Swaps the cls labels of `target` and PROP, gives "PROP" the target's core radius with **no elevation cut at all** (elev_cutoff_deg = -inf, so a helicopter below the station's altitude still counts), and swaps the arrival radii. The identity for PROP.
- **`research/provenance.py`**: `git_sha()`, `data_fingerprint(cfg)`.
- **`research/models.py`**
  - `TypedBaselineModel` (M3 on the current 20 features until M2's features exist): as section 3; equal to M1 with NONE and PROP windows only.
  - `TypedCnnModel` with `TypedCnnSettings` (head weights 1 / 0.5 / 0.5, pos_weight cap 20, sampler shares NONE 2 : PROP 1 : JET 1 : HELI 0.5), all recorded in every run's output; equal to M0 with head weights (1, 0, 0) and no sampler.

### To build, in order (section 8)

1. **X1 tools:** `match_tagged` (calls `evaluate._match_event` once per event, tags each row with its event), the local-shift null, `oracle_ceilings` (U over arrival intervals, U_core, C, E), `fa_rate_ratio`. Val caches only.
2. **Causal-hit and audible-only truth:** a research-side `cpa_sound_ts` column (sound time of minimum slant, from the same apparent geometry) and an event-overlap test against [CPA_sound − 15 s, CPA_sound + window_s + 15 s] (overlap, not the peak second); the inaudible.parquet filter.
3. **`paired_stats`:** two-level week/flight bootstrap with threshold re-choice from resampled val-day weeks, percentile CI, bootstrap p, Holm; McNemar (descriptive) via `scipy.stats.binomtest`; reuses `wilson_interval` and `poisson_interval`.
4. **`strata_recall`** (X2), **`transform_scores`** (X4), **`average_scores`** (X5).
5. **M2 features:** `typed_features(x)` = `window_features(x)` plus the 8 tonal/VLF columns, with every VLF column NaN when the window's VLF block is all exactly 0. `window_features` and `FEATURE_NAMES` stay untouched.
6. **Raw-level mixing (M5/X8/X10), only if rule M fires:**
   - Works on raw sound blocks (`load_sound`: per-second lf/vlf levels in dB and lf/vlf direction histograms), never on stored windows.
   - For a training slot of week group g (with its hum_window_s lead-in), draw with probability p = 0.3 a partner block of the same length from an OTHER or NONE slot of the same group and the same VLF availability. Gain g_dB uniform in -10..0 dB.
   - Mixed level per raw bin: `10 log10(10^(a/10) + 10^((b + g_dB)/10))`, rounded to the storage dtype. Always finite and >= a.
   - Direction histograms: the partner's counts scaled by 10^(g_dB/10), its azimuth rolled by a random offset, then summed and rounded.
   - Re-run `preprocess` on the mixed block (the hum is re-estimated on the mixed scene), cut the stored window ends again, and take the union of the two windows' targets (binary y = either PROP; typed presence = union).
   - Written as a scratch windows tree per week group (fold-independent, reused by X8 and X10), with copy-on-write inputs (section 7). Time reversal then applies to mixed windows as to any training window.
   - Cost: about 1 day of code, then a build of about 1.5 h, about the cost of one stage-3 window rebuild.
   - Tests on synthetic raw blocks: every output finite and >= the target; a partner equal to the target's own background changes hum-removed background bins by less than 1 dB after `preprocess`; direction totals add with the gain; partners never cross VLF availability or week group.
7. **Stage 2:** `build_heli_supplement(cfg, scratch_cfg)` (reuses `select_days`, slots, `_day_features`, `_day_labels`, `end_candidates`, `_day_windows`, `_write_week`; keeps every OTHER end with HELI present, no quota; writes under the scratch root's processed/windows; dedup by (station, ts)), and the airframe purge with its equal-data control.

### Deliberately unchanged

`cv.FINAL_KINDS`, `cv.make_model`, `detector._ModelTypes` / `MODEL_TYPES`, `evaluate.py`, `dataset.py` (including `_KIND_STREAM` and `_build_week`), `labels.py`, `features.py`, `cnn.py`, `config.py`. The research runner builds models itself and never saves bundles.

### Deferred until after Task 20

- An additive `other_cls` column (class of the nearest other_core aircraft) in `labels.label_station_day` and `LABEL_COLS`, with `tests/v1/test_labels.py` updated, at the next relabel.
- A `target=PROP` parameter threaded through `evaluate._truth_row`, `truth_passes`, `_match_event`, `match_events`, `_band_counts`, `summarize` and `threshold_for_far`, with a test that the default output is unchanged. It would replace `as_target`.

### Only if a binary lever wins and is ruled into the headline

- Mixing: a raw-level mixed-window build in the pipeline behind a `cfg.augment_mix_p` (default 0.0), plus a `_mix` `run_suffix`.
- Post-processing: a cfg score-transform flag (default off) applied before `events_from_scores`.
- Each with a test that the default output is unchanged.

### Stage 3 rebuilds (after the cutoff only)

- Use the `build_dataset` function, never the `acras` CLI, on a scratch data root with copy-on-write inputs and its own processed/.
- Patch `acras_v1.config.CFG` before importing any other acras module, and assert `features.N_LF`.
- Results go to a scratch `out_root`.

---

## 10. Merge decisions (Design A vs Design B)

Rows marked "revised" were changed by the review (section 11).

| # | point | A | B | decision and why |
|---|---|---|---|---|
| 1 | Scope | Binary levers plus typed arms | Typed arms first | **Both.** A's binary levers are the bar the typed arms must clear and the only route to a headline change. B's typed core is the research question. Revised: scope is cut to fit before the cutoff (section 8). |
| 2 | Harness | Cache CNN and HGB | Cache CNN only | **A.** HGB is cheap and deterministic, so it gives an exact reproduction check. Averaging and the HGB pair need it. |
| 3 | Attribution | Oracle generous / causal ceilings, rate ratio | Co-hit / pure / multi-pass split, excess-over-null ceiling | **Union.** B's split is checked against `_match_event`. B's E is the expected ceiling that opens the expensive path; A's U is the upper bound that closes it. A's rate ratio and causal variant are reported too. Revised: U over arrival intervals; everything on val days. |
| 4 | Time-shift null | Shift false-alarm events | Circular shift of all events | Revised: **local shifts** of +-2-30 min kept inside daytime on the same val day, 200 repeats, with an hour-of-day cross-check (a uniform start within the same hour). A whole-day circular shift moves daytime false alarms into near-jet-free night hours. |
| 5 | Typed HGB | Gated after E1/E8 (E9) | Ungated 2x2 (E1) | **B.** It costs 2 h and separates classes from features in one run. Its binary arm (M2) is a baseline lever in its own right. |
| 6 | HELI download timing | Last, gated (E14) | Early, before E3 (E2) | **A on timing, with a new constraint:** download into a fresh data root after the headline freeze. New slots in the shared data root would change headline window builds and test slots during Task 18. The download does not affect the PROP question. B's quantities (89 passes, 23.5 h, 0.08 GB) are used. |
| 7 | Supplement | None before E14 | Supplement plus cnn_sup control | **B,** and earlier: the supplement can be built from the 218 HELI passes already on disk, with no download. Every arm with extra windows gets a binary control on the same windows. |
| 8 | Output arms | Sigmoid; softmax plus mixing (mixed windows excluded) | Softmax and sigmoid vs cnn_sup; one-vs-rest pair (E3b) | **Sigmoid primary; one softmax arm without mixing** (A's softmax+mix excluded mixed windows anyway, so it was really no-mix). **B's independent one-vs-rest CNNs are dropped:** they test H4, which is undecidable at this HELI power. The veto rule is tested post hoc with the sigmoid heads. |
| 9 | Mixing recipe | p = 0.3, partner OTHER/NONE, after time reversal | p = 0.3, gain -10..0 dB, VLF-matched partners | **Merged:** A's partners and p, B's gain jitter and VLF matching; p = 0.6 only if 0.3 wins. Revised: mixing is done on raw linear power before hum removal, with `preprocess` re-run (section 9). |
| 10 | Missing VLF | NaN plus strata | Flag channel | **A for round one.** A flag changes the architecture and would need its own binary control. Add it only if the VLF-missing stratum differs by more than 0.10. Revised: the existing VLF columns are NaN too in M2/M3. |
| 11 | Extra features | About 10, including Doppler slope and curvature | 7-8 tonal/VLF | **B.** The probe ranks kinematics last (macro-F1 0.745), and shape features alone reach 0.958. Doppler is deferred. |
| 12 | Win rule | >= max(0.02, 2·SD); Holm McNemar; >= 4/5 folds non-negative; FA upper bound + 0.2 | +2 points; McNemar; bootstrap CI; >= 4/5 positive; FA inside the interval; station guard | **Merged (W).** Revised: W-screen on val during the programme, W-final on test once for a short list, Holm across it on cluster-bootstrap p-values (McNemar descriptive), both recall definitions. False alarms are bounded one-sided by the reference's upper bound. B's station guard is kept. |
| 13 | Reproduction tolerance | 0.02 | About 1 point | **HGB exact, CNN <= 0.02** (MPS non-determinism). |
| 14 | Per-class evaluation code | n/a | `target` parameter in 5 `evaluate.py` functions now | **Class-swap helper `as_target` in research code.** No shared edits while Task 18 and 20 import that code. B's parameter is deferred until after Task 20. |
| 15 | Model registry and RNG stream | n/a | `_ModelTypes`, `make_model`, `_KIND_STREAM['heli']` | **Not needed.** The runner builds models and saves no bundles, and the supplement takes every end, so there is no draw. |
| 16 | Natural-overlap relabel (B E6), history extension (B E7) | n/a | Conditional | **Deferred beyond two weeks.** They need a relabel or about 115 days of downloads and carry no headline value. |
| 17 | Rebuild levers (A E11-E13) | Stage 3 | Absent | Revised: **dropped before the cutoff** (section 8); gated by rule R as report material after it. 1 Hz and 40 s are out of scope. |
| 18 | PSD-ROC (sed_scores_eval) | Diagnostic | n/a | **Skipped:** it is a new dependency. Per-second AP and cross-trigger rates from `as_target` cover it. |
| 19 | Compute scaling at 5 km | About 2.2x windows | About 35% more | **A.** Windows scale with core seconds (54.1 h vs 24.6 h); B's figure counts passes. Re-time from X0. |

---

## 11. Changelog: review of 2026-12-03

| # | severity | finding | resolution |
|---|---|---|---|
| 1 | critical | Overlap mixing summed hum-relative dB windows: NaN/-inf, or mixed windows quieter than either input; blocks X8, X10 and rule M | Mixing moves to raw linear power before hum removal, with `preprocess` re-run on the mixed raw block (sections 7 and 9, item 6). M5/X8/X10 marked as needing this path: about 1 day of code and a 1.5 h scratch build (section 4). New invariant tests specified. |
| 2 | important | G1 null shifted whole days (false alarms moved into night hours); U used the core, not the arrival intervals that make wrong_type rows | Local shifts within daytime of the same val day (hour-of-day permutation as cross-check); U over the 10 km JET / 5 km HELI arrival intervals, U_core reported beside; all on val days (section 6, G1). |
| 3 | important | A hit is any event touching a minutes-long arrival interval, so threshold-lowering gains include chance overlap; rules V and H had no chance baseline | Causal-hit recall (event peak within +-15 s of the sound-arrival CPA) beside recall_core; decisions need both; chance-hit rate per arm for PROP and HELI; V and H use the causal version (sections 5 and 6). |
| 4 | important | Gates G1, M, R and the X4/X5 selection read test folds; X19 re-tests the same folds | Every gate and arm choice on val days and val-group data only; W-screen on val; a registered short list (at most 3 arms) read once on test with Holm; X19 renamed a 3-seed re-run; Task 20 is the only independent test (section 5, "Selection hygiene"; section 6). |
| 5 | important | Typed targets were single-label from the nearest aircraft (a HELI behind a nearer JET trained HELI = 0), and counted aircraft on the ground | `typed_targets` now returns multi-label per-second presence of every airborne aircraft in its class core, from the label geometry, cached per station-day outside data/, with a label-consistency guard (targets.py; tests in test_typed_targets.py). |
| 6 | important | x6_hgb4 differed from M1 in data (dropped windows), weighting (4-class balanced) and stopping (4-class val loss) | Every window kept; M1's PROP-vs-rest weights with JET/HELI weighing as M1 negatives; sklearn's stopping rule on the PROP-vs-rest val loss; shown equal to M1 exactly without typed windows (models.py; section 3). |
| 7 | important | Typed CNN had no sampler; uncapped pos_weight (HELI in the hundreds); head weights (1, 1, 1) not pre-registered | Balanced sampler (NONE 2 : PROP 1 : JET 1 : HELI 0.5), pos_weight on the sampled mix capped at 20, head weights 1 / 0.5 / 0.5 as `TypedCnnSettings` defaults, recorded in every run's output; per-head loss logged per epoch (section 3). |
| 8 | important | Two mutations of the runner's head plumbing passed every test; tiny_study could not run x6_hgb4/x9_cnn3; an untrained head got threshold 0 | Class-specific fake (NONE first, distinct heads) and a per-slot check that the PROP column is what the headline path scored: both mutations now fail tests. A relabelled tiny study runs x6_hgb4 and x9_cnn3 end to end; untrained heads get NaN rows. |
| 9 | important | Exact McNemar treats clustered passes as independent; the bootstrap held thresholds fixed; S from 3 seeds; MDE optimistic | Two-level week/flight cluster bootstrap with the threshold re-chosen per replicate; McNemar descriptive; S from 5 seeds or the bootstrap CI alone; MDE 0.025-0.03, recomputed from X0 + X3 (section 5, "Statistics"). |
| 10 | important | The schedule gave coding one night, and everything waits on the R43 rerun | Realistic schedule from the 03:00 3 Dec rerun end to Task 20 on 13-17 Dec; scope cut to X0 -> X3 -> val X1/X2 -> X6 -> X9 -> one lever; stage 3 and X11 dropped before the cutoff; cutoff to be pinned to the team's train-final date (section 8). |
| 11 | important | Inaudible 3-5 km core passes stay in the test truth as misses for every arm, biasing H7 toward a null | Audible-only recall (inaudible.parquet passes removed from the truth) in every table and paired comparison; H7 and rule R read the audible 3-5 km stratum (sections 5 and 7). |
| 12 | minor | as_target's elevation cut 0.0 still dropped passes below the station's altitude | No cut at all: elev_cutoff_deg = -inf (None would break the unchanged evaluate comparisons); tested with a helicopter below the station. |
| 13 | minor | Fold rows and caches had no provenance, so folds from different builds could mix | git SHA, data fingerprint and settings in every row and fold cache; merge refused on mismatch; a fold fails if the data changes while it runs; G0b compares against tables from the recorded SHA (section 5, "Provenance"). |
| 14 | minor | The X14 airframe purge confounds "unseen" with "less data"; test-side HELI n is about 187, not 218 | Equal-data control M9c; rule H also compares against it; n about 187 quoted (sections 3, 4, 6). |
| 15 | minor | Only the new M2 VLF features were NaN in the VLF-missing period; vlf_mean/vlf_max and the CNN input stay exactly 0 | Every VLF column NaN there in M2/M3 (M1 untouched for reproduction); the VLF-missing stratum reported for every CNN arm (sections 3, 5, 7). |
| 16 | minor | The prior compared numbers on different bases | Both numbers recomputed on val days in X1 before the prior is stated (section 1). |
| 17 | minor | A symlinked raw/ or interim/ in a scratch root is writable and reaches data/ | No symlinks: copy-on-write clones or a fresh root; every research write path asserted outside data/ (section 7, "Operations"). |
| 18 | important | 2026-12-03, stage 0 tools review: X4's hysteresis and minimum duration read future seconds | Both are causal (hysteresis h(t) = max(x_t, min(x_t + d, h(t - 1))); minimum duration = min of the last k seconds), confirmed by the coordinator: spec 6.7 asks for no future data so that the detector works offline or live. Only the centred means read the future and they stay a latency ablation. |
