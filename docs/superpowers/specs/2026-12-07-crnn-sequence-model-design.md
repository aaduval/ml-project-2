# Causal sequence model (CRNN) for the propeller detector — design

Date: 2026-12-07. Status: approved by the user 2026-12-07. Parent spec:
`2026-11-25-acras-prop-detector-design.md`. Rulings: `../plans/2026-11-26-acras-prop-detector-rulings.md`
(R1-R50).

## 1. Intent

The delivered detector is the R46 CNN (`models/final`, threshold 0.9758): pooled CV recall_core
0.847 [0.832, 0.861] at 0.86 FA/h on slot seconds. It sees 20 s of sound; a propeller pass lasts
about 90 s. Its misses concentrate at elevation 15-30° (val recall 0.767, 69 % of misses), at
ACRAS2-8 (0.827 against 0.918) and in winter (0.832 against 0.896), and most of its false alarms
are jets and helicopters (the X1 oracle bound says removing them all would add up to +0.119
recall). No post-processing, averaging or typed head beat it (Stage 0, R47-R48).

The user wants more propeller recall from a more capable model ("advanced ML"). The literature
survey (job file `lit_review.md`, 2026-12-07) found no published work on 1 Hz, 1 frame-per-second
spectra with direction histograms; its strongest transferable lesson is longer context. This
design gives the model the pass's history: a causal convolutional-recurrent network (CRNN) that
reads the last 120 s and scores the last second.

User decisions (2026-12-07): build this before Task 20 ("idea 2"), as approach B, a joint model
("yes, go with B"); the other four survey ideas form a research track after Task 20, designed
separately. Compute may use the user's EPFL SCITAS account (R50).

## 2. Goals, non-goals, anti-goals

Goals
- A new model kind, `crnn`, trained, thresholded and scored by the existing machinery: same
  labels, same training ends, same per-second target (the label of the window's last second),
  same 1 FA/h daytime threshold rule (R45), same event matching and metrics.
- Selected on val days only, registered in a ruling before any test readout, read once on the CV
  test folds (W-final), and, if it wins, trained on groups 0-3 with its threshold on group 4 and
  delivered as `models/final` for Task 20 (13-17 Dec).
- Training runs on a SCITAS GPU; the laptop stays able to score with the bundle (MPS or CPU).

Non-goals
- Self-supervised pretraining, noisy-label methods, harmonic features, PCEN (research track).
- Fusing the two stations (parent spec non-goal: no localisation between stations).
- Real-time serving.

Anti-goals (failure even if the numbers look good)
- Any use of seconds after the scored second (parent spec 6.7: the window ends at the labelled
  second; works offline or live).
- Choosing the architecture, epochs or any setting on test folds or eval days.
- Data anywhere except the laptop and the user's SCITAS account (R50); the API key on the cluster.
- A gain that comes only from spending more false-alarm budget than the CNN (W-final condition 5).

## 3. Constraints

- Window and labels: parent spec 6.7 (window ending at the labelled second), R30 (a window is
  valid only if every second is present and hum_ok), R31/R32 (end sampling and quotas).
- No absolute bearing (R36): the azimuth input is rotated as the CNN rotates it.
- Noise maps from training groups only (R39); eval/robustness guard `assert_not_eval` (R41);
  CV tables merged by fold (R42); 5 km core (R43); refined threshold (R45).
- Selection hygiene from the research plan (`docs/research/2026-12-02-three-type-plan.md`,
  section 5 and gate W): W-screen on val, short list registered before the test readout,
  W-final once, nothing tuned after it.
- Dates: registration by 11 Dec; if the CRNN is not registered by then, Task 20 runs the CNN
  alone on schedule.
- Laptop: 8 GB RAM. SCITAS: GPU node, Slurm.

## 4. Approaches considered

- A. Two-stage: the trained CNN emits a 32-value summary per second; a small recurrent model reads
  the last 120 s of summaries plus the direction track. Needs out-of-fold CNNs inside each fold
  (about 15 extra CNN fits per CV run) so the second stage never sees in-sample summaries.
  Dropped: the stacking is easy to get subtly wrong, and the GPU removes its cost advantage.
- **B. Joint CRNN (chosen by the user).** Convolution over each second's spectrum and direction,
  a unidirectional recurrent layer over 120 s, trained end to end on the same targets. No
  stacking; about 6× the CNN's input per window, which a GPU absorbs.
- C. Hand-made pass features (score trajectory, azimuth sweep over 120 s) into boosted trees.
  Dropped: close to X4 smoothing, which gained +0.009.

## 5. Design decisions

1. Context: `window_s = 120` for the `crnn` kind only. The bundle stores it in its scoring
   config, so `score_sound` cuts 120 s windows for this bundle and 20 s windows for the CNN.
   Validity stays R30 (all 120 s present and hum_ok); the extra unscored time after a gap is
   about 100 s per dropout, under 1 % of a day at ACRAS1-8's 2-5 dropouts.
2. Training data: the CNN's exact training ends (the end seconds and labels stored in today's
   20 s week files), each window extended back to 120 s; ends whose 120 s window is invalid drop
   out and their count is logged per class. `build_dataset` is not rerun at 120 s: at
   `window_s = 120` it would redraw NONE and OTHER ends from 120 s all-NONE pools (dataset.py
   end_candidates, _build_week), which changes the negatives. Exact ends keep the comparison a
   test of context alone, and their negatives are realistic: the 100 s before a NONE end may hold
   a pass that just ended or a jet, as at scoring time. The 120 s windows live in their own tree
   (for example `data/processed/windows_w120/`), never under `windows_dir`.
3. Inputs per second: the 163 hum-removed bands (as the CNN), the azimuth histogram rotated by
   `rotate_azimuth` over the whole 120 s window (anchor: first peaked second), the elevation
   histogram. `nd` unused (site-free headline model, R37).
4. Output: one logit for the last second, from the recurrent state at the last step.
   Unidirectional only.
5. Time-reverse augmentation (R40): off for `crnn` (my call, see section 7). The CNN keeps it.
6. Training: early stopping on the val group's windows by average precision, as the CNN. Seeds:
   one seed for selection; the 5-seed noise bar S stays the CNN's 0.013 (X3).
7. Selection: the research harness gets an experiment `x20_crnn` that writes val and sealed test
   caches per fold exactly like `x0_cnn`. W-screen against `x0_cnn` on val: recall_core and causal
   recall both up by at least 0.01, no station down by more than 0.03. At most 3 architecture
   variants are tried on val; the best by min(change in recall_core, change in causal recall)
   is the one registered.
8. W-final: one registered comparison (`x20_crnn` against `x0_cnn`), read once on the test
   folds, all six conditions of gate W on both recalls. Pass: `train-final` for `crnn`, and that
   bundle becomes `models/final`, with the CNN bundle kept beside it as `final_cnn`. Fail: the
   CNN stays.
9. Compute: the `data/` directory (14 GB) and the code go to the user's SCITAS account; jobs run
   under Slurm on one GPU; results, caches and bundles come back to the laptop; cluster copies
   are deleted at project end (R50). Cluster facts (course forum, 26 Nov - 3 Dec 2026): Kuma
   (`kuma.hpc.epfl.ch`, EPFL network or VPN), account `cs-433`, partition `l40s` (students
   report `Invalid qos specification` on `h100`), no GPU-hour cap but a per-person limit on
   simultaneous jobs. Data goes in the private home directory (`chmod 700`), never in
   `/work/cs-433`, which every student of the course can read. `cnn.device()` gains a CUDA branch (CUDA, then MPS, then
   CPU). There is no laptop training fallback (8 GB RAM cannot hold 120 s windows): if the
   cluster is not usable by 9 Dec, the CRNN moves to the research track and Task 20 runs the CNN.
10. Metrics: every readout (W-screen, W-final, CV tables) uses the evaluation config with
    `window_s = 20`, so the causal-hit window stays the registered [CPA_sound - 15 s, CPA_sound +
    35 s] for both arms. The 120 s length lives only in the `crnn` bundle's scoring config and the
    experiment's model config. A CRNN that peaks late is therefore not credited with causal hits
    the CNN could not get.
11. Reference and provenance: the reference is the existing `x0_cnn` caches (seed 0, the R48
    reference that reproduces R46's 0.847); it is not rerun. stage0 accepts runs only when their
    `data_fp` matches today's (provenance.py data_fingerprint: labels, 20 s windows, inaudible
    flags, calibration, by path relative to `data/`, size and mtime in ns). Since the 120 s tree
    stays outside `windows_dir` and the CRNN is built from the same labels and ends, the
    fingerprint is unchanged; the 120 s tree gets its own fingerprint in the CRNN's provenance.
    The copy to the cluster must preserve mtimes (rsync -a); the builder checks that the cluster's
    `data_fp` equals the laptop's before any training run, and stops for a ruling if it does not.
    Readouts run on the laptop.

## 6. Left to the builder

- Layer sizes, kernel shapes, GRU or causal temporal convolution, dropout, batch size, learning
  rate, within the 3-variant budget.
- How 120 s windows are stored (float16 week files in their own tree, or on-the-fly cutting
  from stored per-second features) as long as training and scoring cut identical windows.
- Slurm scripts, environment setup on the cluster, transfer commands, determinism settings
  (CUDA against MPS differences are tolerated; scores are compared on the same device per run).
- Tests: the existing test style (synthetic `tiny_study`), one test that scoring reads no second
  after the scored one, one that the rotation invariance of R36 holds for 120 s windows.

## 7. Calls made in this draft (for the user to check)

- Time reversal off for the CRNN: its output belongs to the last second, and reversal would put
  that second first.
- Validity over the full 120 s (no masked gaps), because the coverage loss is under 1 %.
- Training on the CNN's exact ends, not ends redrawn at 120 s (section 5.2).
- Causal recall judged with the registered 20 s window for both arms (section 5.10).
- The existing `x0_cnn` caches as the reference; no laptop fallback for training.
- One seed for selection; the CNN's noise bar is reused.
- The CNN stays beside the CRNN in `models/` for Task 20's comparison tables.
