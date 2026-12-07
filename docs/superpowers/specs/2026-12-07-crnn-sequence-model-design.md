# Convolutional-recurrent model (CRNN) for the propeller detector — design

Date: 2026-12-07, revised 2026-12-08 (20 s input). Status: revision awaiting the user's approval
(the 120 s version was approved on 2026-12-07). Parent spec:
`2026-11-25-acras-prop-detector-design.md`. Rulings: `../plans/2026-11-26-acras-prop-detector-rulings.md`
(R1-R50).

## 1. Intent

The delivered detector is the R46 CNN (`models/final`, threshold 0.9758): pooled CV recall_core
0.847 [0.832, 0.861] at 0.86 FA/h on slot seconds. Its misses concentrate at elevation 15-30°
(val recall 0.767, 69 % of misses), at ACRAS2-8 (0.827 against 0.918) and in winter (0.832
against 0.896), and most of its false alarms are jets and helicopters. No post-processing,
averaging or typed head beat it (Stage 0, R47-R48).

The user wants more propeller recall from a more capable model ("advanced ML"), and the
supervisor meeting of 2026-12-08 asked for "a baseline, a CNN and other models", with 20 s slices,
one prediction per second, and our team delivering the propeller line only (the other teams
deliver jet and helicopter). The CNN pools its 20 s window over time and frequency, so it sees
which bands are loud but not in what order they change. This design adds a model that reads the
same 20 s window second by second, in order: a convolutional-recurrent network (CRNN).

User decisions: approach B, a joint model (2026-12-07, "yes, go with B"); input limited to 20 s
(2026-12-08, "might help to limit to 20s to get faster compute"). A 120 s context stays an idea
for the research track after Task 20, with the other four survey ideas (job file
`lit_review.md`). Compute may use the user's EPFL SCITAS account (R50).

## 2. Goals, non-goals, anti-goals

Goals
- A new model kind, `crnn`, trained, thresholded and scored by the existing machinery: the same
  stored 20 s windows, labels, ends and per-second target, the same 1 FA/h daytime threshold rule
  (R45), the same event matching and metrics.
- Selected on val days only, registered in a ruling before any test readout, read once on the CV
  test folds (W-final) and, if it wins, trained on groups 0-3 with its threshold on group 4 and
  delivered as `models/final` for Task 20 (13-17 Dec).

Non-goals
- Context longer than 20 s, self-supervised pretraining, noisy-label methods, harmonic features,
  PCEN (research track).
- Jet or helicopter outputs (other teams); fusing the two stations; real-time serving.

Anti-goals (failure even if the numbers look good)
- Any use of seconds after the scored second (parent spec 6.7: the window ends at the labelled
  second).
- Choosing the architecture, epochs or any setting on test folds or eval days.
- Data anywhere except the laptop and the user's private SCITAS home (R50); the API key on the
  cluster.
- A gain that comes only from spending more false-alarm budget than the CNN (W-final condition 5).

## 3. Constraints

- Windows and labels: parent spec 6.7, R30-R32 (unchanged; the existing 20 s week files are used
  as they are, so the data fingerprint and the `x0_cnn` reference caches stay valid).
- No absolute bearing (R36): the azimuth input goes through `rotate_azimuth` as in the CNN.
- R37 (no `nd`), R39 (noise maps from training groups), R40 (time-reversed training copies),
  R41 (eval guard), R42 (tables merged by fold), R43 (5 km core), R45 (refined threshold).
- Selection hygiene from the research plan (`docs/research/2026-12-02-three-type-plan.md`,
  section 5 and gate W).
- Dates: registration by 11 Dec; if the CRNN is not registered by then, Task 20 runs the CNN.

## 4. Approaches considered

- A. Two-stage (CNN summaries into a recurrent model): dropped, stacking leakage risk.
- **B. Joint CRNN (chosen).** A per-second encoder of the spectrum and direction, a recurrent layer
  over the window's seconds in order, trained end to end.
- C. Hand-made trajectory features into boosted trees: dropped, close to X4 smoothing (+0.009).
- 120 s context (B as approved on 2026-12-07): moved to the research track by the 2026-12-08
  revision; it needed a 120 s window rebuild, its own data fingerprint and a GPU.

## 5. Design decisions

1. Input: the stored 20 s windows, unchanged (`window_s = 20`, `load_windows`, `score_sound`).
2. Per second: the 163 hum-removed bands, the azimuth histogram rotated once per window by
   `rotate_azimuth` (anchor: first peaked second), the elevation histogram. `nd` unused.
3. Model: a shared per-second encoder (convolution along frequency for the spectrum, a small
   projection for azimuth and elevation), then a recurrent layer over the 20 seconds, then a head
   giving one logit for the window's last second. The recurrent layer may read the window in both
   directions: every second it reads is at or before the scored second.
4. Training: as the CNN (`CnnModel.fit`): class-weighted BCE, Adam, early stopping on the val
   group's windows by average precision, time-reversed training copies (R40).
5. Device: CUDA, then MPS, then CPU (`cnn.device()` gains the CUDA branch, which the CNN shares).
6. Selection: the research harness gets an experiment `x20_crnn` that writes val and sealed test
   caches per fold exactly like `x0_cnn`. W-screen against the existing `x0_cnn` caches (seed 0,
   the R48 reference) on val: recall_core and causal recall both up by at least 0.01, no station
   down by more than 0.03. At most 3 variants are tried on val (named `x20_crnn`, `x20b_crnn`,
   `x20c_crnn`); the best by min(change in recall_core, change in causal recall) is registered.
   One seed; the CNN's noise bar S = 0.013 (X3) is reused.
7. W-final: one registered comparison (the chosen variant against `x0_cnn`), read once on the test
   folds with `stage0 --x5`-style paired statistics, all six conditions of gate W on both recalls.
   Pass: `train-final --model crnn`, and that bundle becomes `models/final` with the CNN kept as
   `final_cnn`. Fail: the CNN stays; the CRNN is still reported as one of the "other models".
8. Compute: training runs where it is fastest. The laptop can train it (same window memory as
   the CNN); SCITAS Kuma (`kuma.hpc.epfl.ch`, account `cs-433`, partition `l40s`, data in the
   private home only, never `/work/cs-433`) is used if a 5-fold run takes more than about 2 h on
   the laptop. A cluster copy must reproduce the laptop's `data_fp` before any run counts
   (rsync -a keeps mtimes); readouts run on the laptop.

## 6. Left to the builder

- Layer sizes, kernel shapes, GRU or LSTM or temporal convolution, uni- or bidirectional,
  dropout, batch size, learning rate, within the 3-variant budget.
- Slurm script and cluster environment, if the cluster is used.
- Tests in the existing style: shapes and output range, determinism under a fixed seed, rotation
  invariance (R36), save and load round trip, `score_sound` on a bundle of kind `crnn`.

## 7. Calls made in this revision (for the user to check)

- Time-reversed training copies stay on, as for the CNN (spec 6.8, R40); the 120 s version turned
  them off because reversal moved the scored second 120 s away.
- A bidirectional recurrent layer inside the window is allowed: it reads no second after the
  scored one.
- The laptop is the default trainer; the cluster only if a run is slow.
- One seed for selection; the CNN's noise bar is reused; the CNN stays beside the CRNN in
  `models/`.

## 8. Supervisor requests folded into this plan (2026-12-08)

From the supervisor call of 2026-12-07/08 (user's notes): the output is a 0-1 score every second
that a person reads (no automatic decision), and they want one graph per model of detection rate
against false alarms.

1. Graph: for each model (baseline, CNN, CRNN), detection rate (recall_core, %) on the y axis
   against false alarms per 24 h on a log x axis (1 to 1000), pooled over the CV folds' val days
   (and, in Task 20, on the eval days), with the operating point of the threshold rule marked by
   an x. For each false-alarm level, each fold takes the lowest threshold whose own FA/day stays
   at or under that level; counts are summed over folds. A `report.py` function writes the CSV
   and the figure; the report text stays the students' own (supervisor rule: no AI in the report).
2. Readable scores: each bundle gets a monotone calibration map fitted on its threshold days
   (isotonic on the per-second score against "this second is inside a core PROP pass", my call
   of target), applied after the model in `score_sound`, so 0.7 means about 70 %. The threshold
   is re-expressed on the calibrated scale; recall and false alarms are unchanged because the
   map is monotone. Ties created by the isotonic steps must not change events: the builder checks
   that every metric of the CNN bundle is identical before and after calibration, and falls back
   to Platt scaling if they are not.

Decided the same day, outside this plan: HGB stays the baseline (no Gaussian process); one study
week each in April, May and September is added after Task 20.
