# Hard negatives and motion inputs for the propeller detector — design

Date: 2026-12-08. Status: draft for the user's approval. Parent spec:
`2026-11-25-acras-prop-detector-design.md`; rulings `../plans/2026-11-26-acras-prop-detector-rulings.md`
(R1-R54).

## 1. Intent

A profile of every false alarm on the continuous val days (1,069 h, CNN at the R45 threshold, job
file `fa/fa_profile.py`, 2026-12-08) found 473 false-alarm events (10.6 per 24 h): 76 % overlap a
JET/HELI arrival window, 21 % have no tracked aircraft, 3 % are untracked sweeping sources. A
time-shift null puts the jet-caused share at about 12.5 % (59 events): jets cover 60 % of scored
seconds, so most jet overlaps are coincidence. ACRAS2-8 has 63 % of the false alarms. The CRNN's
extra false alarms (R53) are almost all non-aircraft sounds, at ACRAS2-8 and around dawn; HGB's are
non-aircraft sounds at night. The models are confident on them (median peak 0.996).

Training negatives today are random background (all-NONE 20 s windows from 12 random 5-min slots per
day, up to 5 per PROP window) and jets within 3 km (up to 2 per PROP window). The sounds that fool
the model are rare in that sample. The user chose (2026-12-08): "1 and 2 via preprocessing rework
to get more relevant data", then "A": the models get the motion of the direction peak as an
explicit input, and hard negatives are mined by a first-round model and added to a second round.
The user then asked (2026-12-08) for options 1, 2, 3 and 5 of the false-alarm proposal: a review
pack of false alarms (1), the noise-density input (2), a per-station threshold (3) and hard-negative
training (5, this design).

Done before this design (job files, descriptive, pre-R54 caches):
- Review pack (option 1): 56 images in `results/review/fa_val_x0_cnn/` (main clone, git-ignored,
  never published): 30 no-aircraft, 10 untracked, 10 jet-overlap false alarms and 6 real propeller
  passes, each with spectrogram, azimuth, elevation and score over the alarm +- 2 min. The user's
  verdict on how many no-aircraft alarms are planes sets the candidate filter (5.2).
- Per-station threshold (option 3, `fa/per_station_th.py`): the R45 rule applied to each station's
  own val days lowers pooled val recall_core for the CNN (0.858 -> 0.833: ACRAS1-8 0.918 -> 0.927,
  ACRAS2-8 0.827 -> 0.784) and HGB (0.764 -> 0.761), and moves the CRNN by +0.006 (0.890 -> 0.896).
  ACRAS2-8 spends more than its share of the budget (1.11 daytime FA/h under the pooled rule), and
  holds two thirds of the core passes, so restricting it costs more than ACRAS1-8 gains. It is
  reported as the spec 6.8 site option result and is not an arm.

## 2. Goals, non-goals, anti-goals

Goals
- Fewer false alarms from non-aircraft sounds at the same recall, or more recall at the same
  1 FA/h daytime cap, measured on val days first and then once on the test folds (gate W).
- The same pipeline for CV, the research harness and `train-final`, switched on by config flags,
  so the R54 CNN stays the reference.

Non-goals
- New downloads, new labels or new label rules; the 120 s context; the CRNN; HGB feature changes.
- A per-station threshold arm (option 3 measured above: no gain).

Anti-goals
- Teaching the model that an aircraft without ADS-B is "not a plane".
- Mining from any second the fold evaluates on (its val group or test group) or from eval and
  robustness days.
- A gain that only spends more false-alarm budget (W-final condition 5).

## 3. Constraints

- R36 (no absolute bearing), R37 (no `nd`), R39 (fold noise maps from training groups), R40 (time
  reversal of training windows), R41 (`assert_not_eval`), R43 (5 km core), R45 (threshold rule),
  R54 (29 study weeks).
- Selection hygiene of the research plan (W-screen on val, registration, W-final once).
- Task 20 runs once, after this, on the delivered model (plan: 13-17 Dec). Default (my call):
  if W-final has not been read by 12 Dec evening, Task 20 runs on the R54 CNN and the arms are
  reported as research results.

## 4. Approaches considered

- **A. Two-round mining (chosen).** Round 1 trains as today, scores the training groups' whole val
  days, the highest-scoring negative windows join the training set, round 2 retrains. Targets what
  the model actually gets wrong; doubles training time.
- B. Rule-based selection (loud, tonal, strong direction peak): one round, but may not match what
  the model confuses.
- C. More random background from the same days: simplest, few hard cases.

## 5. Design decisions

1. **Mining source.** The whole val days (sound already downloaded, 29 days x 2 stations) of the
   fold's training groups only, on station-days `select_days` keeps. For `train-final`: the val
   days of groups 0-3. The fold's val group (early stopping and threshold) and test group are never
   mined. Eval and robustness days never are: mined ends pass `assert_not_eval`, as in
   `_day_windows`. Scoring uses `score_slots(round1, val_day_slots(train_groups, cfg), cfg)`, the
   call the threshold step already makes; the mined windows are then cut again from the sound.
   The stored training slots are planned on every study day, val days included, so a candidate
   whose window shares any second with a stored training window of the same station is dropped.
2. **Candidates.** Window ends on the `train_stride_s` grid whose 20 s window is valid (R30) and
   whose 20 labels contain no PROP and no UNSURE (NONE and OTHER only), and none of whose seconds
   carries the fold's sweep flag (`sweep_mask` with the fold noise maps, R39: the seconds the
   evaluation calls "untracked"). UNSURE and the sweep flag catch only high, steady, off-map
   sweeps (elevation >= 15 deg, 0.3-8 deg/s), so a low, weak or irregular aircraft without ADS-B
   can still be a candidate; how far to go beyond this depends on the review pack (open question).
   The stored label of a mined window is its end second's label (NONE or OTHER), as today.
3. **Selection.** The round-1 bundle scores the candidate days (`score_sound`, raw scores). Mined
   ends are taken in decreasing score order, at least `window_s` apart on the same station (no
   overlapping windows), up to `hard_neg_ratio` x (that station's PROP training windows, counted
   before time reversal), default 1.0. The quota is per station, so ACRAS2-8 (63 % of the false
   alarms, the station that lost recall in R48 and R53) cannot take the whole budget, and the
   station mix of negatives follows the station mix of positives. Round 1 is the arm's own model
   with `hard_negatives` off (for `x22_cnn_hn_mo` the motion CNN; for HGB, HGB).
4. **Round 2.** A fresh model with the same seed and settings trains on the stored windows plus the
   mined ones (both time-reversed when R40 is on), early-stops on the val group's windows and is
   thresholded on the val group's val days exactly as today. The bundle provenance records the
   number of mined windows per station and their label mix.
5. **Motion channels (CNN).** From the stored per-second azimuth and elevation histograms, three
   extra channels per second: azimuth-peak velocity (deg/s, from `azimuth_peak`, wrapped to
   [-180, 180), 0 when either second has no peak), elevation-peak velocity (deg/s), and a 0/1 flag
   "this second has an azimuth peak". The direction branch input grows from 225 to 228 channels.
   Velocities are differences, so R36 holds. Nothing changes on disk; the CNN computes them in its
   input step, and its saved meta records the flag so scoring rebuilds the same input.
6. **Flags.** Config `hard_negatives: bool = False`, `hard_neg_ratio: float = 1.0`,
   `cnn_motion: bool = False`. `run_suffix` adds `_hn` and `_mo` so flagged CV tables and bundles
   never overwrite the reference ones; `select_final`'s flag check (`_check_flags`) is extended to
   the new flags. The research runner takes each arm's flags from its experiment entry (not from
   the CLI), records them in the provenance `settings`, and names the run by the arm name only (no
   second suffix). The by-kind false-alarm readout (no aircraft / overlapping a JET or HELI arrival
   window / untracked, per 24 h, events not rows) moves from the job script into `stage0 --pair`.
7. **Experiments and selection.** Pre-registered research arms against the R54 `x0_cnn`:
   `x22_cnn_hn_mo` (both), `x22b_cnn_hn` (hard negatives only), `x22c_cnn_mo` (motion only),
   `x22d_cnn_nd` (option 2: `use_noise_density`, the existing site option, R37).
   W-screen on val (both recalls up by at least 0.01, no station down by more than 0.03; the
   readout also reports false alarms per 24 h by kind, no-aircraft / jet / untracked). The best
   by the min rule is registered, read once on the test folds (W-final, six conditions). If it
   wins, `train-final` with its flags writes `models/final{suffix}` (R40 naming unchanged) and a
   ruling copies it to `models/final` through `select-final --force --reason`; otherwise the R54
   CNN stays. If `x22d_cnn_nd` wins, the delivered model needs a noise map per station (a site
   option, spec 6.8), stated in the ruling. Task 20 then runs once on `models/final`.
8. **Compute.** Kuma (`cs-433`, `l40s`, at most 8 cores per GPU and 5.9 GB per core; binaries from
   `~/acras/repo/.venv/bin`, since compute nodes have no `uv`). Mining adds one scoring pass over
   about 26 station-days of val sound per fold plus a second training round; `x22d_cnn_nd` is one
   ordinary CV run.

## 6. Left to the builder

- Where the mining lives (one function shared by `cv._fit_bundle`, `research.run._fold` and
  `train_final`) and how mined windows are held (in memory per fold is enough).
- Tests in the existing synthetic style: no mined end from the val or test group or from eval days;
  no mined window contains PROP or UNSURE; the quota and spacing; motion channels invariant under
  azimuth rotation and zero for a fixed source; a saved CNN with `cnn_motion` reloads and scores
  identically; flags off reproduce today's outputs exactly.

## 7. Calls made in this draft (for the user to check)

- Mining only from whole val days of training groups (not from the training slots, which round 1
  has already seen).
- OTHER (jet) windows are minable too, since 12.5 % of false alarms are jet-caused.
- Quota 1 hard negative per PROP window, non-overlapping, highest scores first.
- Motion channels for the CNN only; HGB keeps its existing motion features (`az_slope_deg_s`,
  `az_circ_std_deg`) and gets the hard negatives through the same flag.
- Four pre-registered arms, so the report can say which change helps.
- Per-station quota; round 1 = the arm's own model without hard negatives.
- Candidates with the fold sweep flag are dropped (beyond UNSURE).
- Task 20 falls back to the R54 CNN if W-final is not read by 12 Dec evening.
