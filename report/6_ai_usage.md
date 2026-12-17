# Use of AI tools

Source for the appendix on AI tools that the course requires. One entry per step: what the AI did, what we did, what was checked and what was not. "The AI" is
Claude Code; a sub-agent is another instance of it, started for one task. The steps are in their order, without dates.

**In short.** The AI wrote the code of the second approach and, from what the repository shows, much of that of the first. It ran the recorded experiments of the second one and wrote the
working documents of this repository. It also proposed the plans and most of the rules. We chose the subject, corrected and approved the plans, the rules and the data to take, and we answer for the results. The AI drafted the text of the report and the slides, which we review and correct.

1. [First approach](#first-approach)
2. [Second approach](#second-approach)
3. [The two approaches in one repository](#the-two-approaches-in-one-repository)

## First approach

This part holds only what the repository shows.

- **Design and plans.** Specifications and plans are in [`docs/v1_design/`](../docs/v1_design/). The plans are written "for agentic workers": a list of tasks with boxes to tick, that
  AI agents carry out one by one ("subagent-driven development").
- **Code.** The rulings R1 to R32 were made while the tasks were carried out and were copied from the ledger of these agents (kept outside git). 19 of the first commits name Claude Sonnet 5.5 as
  co-author; the later ones carry no such line, by a rule of the project (R27), so its absence says nothing. The network with memory was built by several agents working in parallel (§1 and §8.4 of the [record](3_all_experiments.md)).
- **Research.** A workflow of eight agents prepared the research plan on three types of aircraft: three audits (data, how well the types separate, earlier work and code) and two experiment designs
  ([plan](../docs/v1_design/three_aircraft_types_plan.md)).
- **Reviews.** The plan, the code and the analyses were reviewed several times, and the faults found are listed in §5: for instance a direction that leaked through tied bins, a threshold search that was too coarse,
  and test results that were not sealed. §8.4 lists what went wrong with the agents themselves.
- **What we decided.** The rulings quote our decisions: the 5 km radius after the meeting with the supervisors (R43), closing the list of ideas and reading the test folds once (R47), not training the networks with several types
  (R49), the use of the GPU cluster (R50), three more months (R54), the curves of every model (R58).
- **Checks.** Automatic tests at each merge, 313 to 697 of them (§7). From the research stage on, each change was judged by a rule written before its result was read (§3.4).
- **Not checked:** the spectrograms of the false alarms, prepared for a visual check, were not graded (§4.13 and §6.4).
- **Report.** During this approach, the working rules of the project forbade the AI to write the text of the report (§8.4). The supervisors lifted this rule later ([step 22](#22-report-and-slides)).

## Second approach

### How the work was shared

This approach was built with the AI from its first day. Its commits do not name the AI, by our choice, although the AI wrote the code. The share of the AI grew:

- **At the start,** the AI built the data side (download, labels, preprocessing, choice of the days) and the evaluation; we were to write every model and its features ourselves, to learn by
  doing, and each would review the code of the other.
- **Once a plan was approved,** the AI worked alone on the data side, settled by tests the questions that the data can answer, and came back at the decision points.
- **From the first models on,** the AI wrote the code of the features and of the models too, and explained it. We decided, reviewed the choices and read the results. The AI committed and pushed the
  code at our request.
- **From the first networks on,** the AI also launched the training runs. For an afternoon and the night that followed, it worked without questions, on plans and rules that we had approved before. It could not
  merge into the main version nor open the test days.
- **Choices made by the AI alone:** the details of R65, R66, R67, R79, R83 and R87, and the results kept or refused in R89 and R91, where it applied the rule that we had fixed. We have not confirmed each of them one by one.

### 1. Planning

- **Tool:** Claude Code (Claude Opus 5.5).
- **AI:** read the course brief, the IAV kick-off slides and the ACRAS API documentation; ran a structured
  interview (four rounds of questions with recommended answers) to scope the second approach; wrote its plan, its decisions and its glossary (now in
  `report/2_what_worked_what_failed.md`, the rulings and the Terms of the root `README.md`).
- **We:** made every scoping decision (propeller target, 5 km sphere, one model for both stations, meteo
  variants, metrics, split of work) and corrected the AI's proposals where they did not fit (e.g. meteo kept as a
  model input, per-train SBB tags dropped).
- **Research sub-agents:** two AI agents searched the web for (1) aircraft type and propulsion sources and ADS-B
  emitter categories, (2) Swiss open railway data. Findings with source URLs in [`4_data_and_preprocessing.md`](4_data_and_preprocessing.md) and in
  [`2_what_worked_what_failed.md`](2_what_worked_what_failed.md#7-note-the-trains-at-tannay). The agents
  fetched the sources themselves; the findings were not re-checked by hand.

### 2. Specification

- **AI:** wrote its own working instructions for the project, then turned the planning conversation into a specification.
- **We:** approved its scope and the two places where the code is tested from end to end (raw cache → dataset, evaluation).

### 3. API first look

- **AI:** wrote a throwaway exploration script (`scripts/analysis/v2/api_first_look.py`); tested authentication on the REST
  API and the WebSocket; measured the format, value ranges, completeness, speed and volume of SONIC, flight and meteo
  data; probed coverage once per day since August 2025; counted aircraft passages in a 7-day flight sample; wrote
  the report of this first look (now in `report/4_data_and_preprocessing.md`) with a recommendation for the go/no-go decision (D1).
- **We:** retrieved the OpenAPI spec and the station and zone replies through the web login (the swagger page
  refuses the API key), approved a larger request budget than planned.
- **Checked:** REST and WebSocket SONIC values compared second by second (identical); rate limit read from the
  server's 429 reply; profile start date found by binary search. **Not checked:** the propeller classification of the
  sample (by hand from type designators, not from ICAO Doc 8643) and the LF bin mapping (inferred from the data).

### 4. Data pipeline, built by the AI alone

- **We:** decided D1 (go, far radius 8 km), D2 (60 days, 48 training + 12 test) and the scope of the night
  (data side only, no model code, standardization left to us), then let the AI work unattended for a night.
- **AI:** wrote the package (`src/acras_v2/`): REST client with an immutable cache, download
  stages, aircraft types from ICAO Doc 8643 and OpenSky, meteo per station, labels at emission time with passages,
  feasibility and weather per day, day selection and folds, frame arrays and `get_window`, plots of labels over
  the spectrograms, the report command; ran the downloads and the build overnight; recorded every choice it made
  alone for review (R65 to R67).
- **Sub-agent:** one AI agent wrote the evaluation module and its tests from the spec; the main AI reviewed the
  code, ran the tests, and added one metric after the agent pointed out a weakness of the false alarm definition.
- **Checked:** 34 seam tests on hand-made inputs (labels at emission time, three zones, passages, invalid frames,
  splits, evaluation); label counts against the sample of the API first look; plots of passages over the real spectrograms.
  **Not checked:** the full-period numbers by hand; the evaluation on real model outputs (no model yet).

### 5. Far radius 10 km, aircraft audit, audibility vs distance

- **We:** read the build report, asked how aircraft are classified and why the far radius was 8 km, and decided
  to go back to 10 km (the blind side beyond 8.1 km exists at any radius).
- **AI:** explained the classification chain (ADS-B type code → ICAO Doc 8643 description → class,
  OpenSky as fallback); found and fixed a gap in the fallback (ADS-B codes unknown to Doc 8643 skipped OpenSky);
  added a per-aircraft audit table, a full-period passage list and an airborne-only propeller distance; set the far
  radius to 10 km, rebuilt the labels and the full-period statistics; measured the side effect (aircraft on the
  ground at Geneva airport); wrote an audibility-vs-distance analysis on the training days with a figure.
- **Checked:** 62 tests (new: type lookup order, a 9 km propeller now don't-care, an 11 km one negative, a ground
  aircraft flagged, the line-excess score on synthetic spectra); positives and passages identical at 8 and 10 km on
  the 60 days; the figure inspected. **Not checked:** the audit table row by row (left to us); the
  audibility score is a coarse lower bound, not a measure of what a trained model can hear.

### 6. Objects on the ground ignored

- **We:** chose to ignore everything on the ground (aircraft and airport vehicles).
- **AI:** changed the label builder, the table format, the report and the tests; rebuilt the labels and
  the full-period statistics; traced the 8 passages that disappeared back to the raw flight data.
- **Checked:** 64 tests; on the 60 days, don't-care drops by the frames flagged before as ground-only (one second of
  difference). The AI had announced that no positive would be lost; this was wrong, its check only covered aircraft
  that were never airborne within 5 km. The lost passages are ghosts of the flight data. **Not checked:** how many of
  the remaining short passages are ghosts (looked at later, entry 48 of the record).

### 7. Normalization and sampler

- **We:** asked for noisy non-propeller sounds and as many propeller passages as possible in the training data, and
  chose to train on the current 60 days first and add days only if the learning curve still rises.
- **AI:** proposed the standardization scheme; wrote `training.py` (statistics, sampler with loud and
  aircraft negatives, learning-curve subsets, window loading) and its tests.
- **Checked:** 72 tests with known answers; on the 9 validation days the normalized spectrograms have a mean within 0.07
  of 0 and a standard deviation of 0.98 to 1.00. **Not checked:** whether the negative mix is the best one (needs a model).

### 8. Evaluation rule A, plan for the models

- **We:** chose the false alarm rule, the model order (baselines, LightGBM, then a CNN) and dropped the
  weather variants. Gave the results of the first approach as a second opinion.
- **AI:** proposed the model order, the settings to test and the leakage rules; implemented rule A, the
  fixed threshold (mandatory on test days) and the recall by engine and by seen / unseen aircraft; screened the 60 days
  for a sensor fault mentioned in that report.
- **Checked:** hand-made scenes for each rule; dummy detectors (always on, random, perfect) on the real validation labels.

### 9. Features, simple models, first results

- **We:** approved the plan and the four simple models, set the limits for the night (no large download).
- **AI:** wrote the compact files, the 37 features, the four models, the score with its bootstrap, the results
  table, the error analysis and the download of the extra hours; ran the four models; wrote
  the report of experiment 1.
- **Checked:** 125 tests; two controls on LightGBM (detections shifted by one hour, shuffled labels) fall to about 0; at
  least 2 days between training and validation days; the figure inspected. A test found a mistake of the AI: a feature
  depended on the absolute direction when two azimuths were equally strong (fixed before the runs).
  **Not checked:** the noise between seeds, the source of the false alarms, the LightGBM settings; we have not
  reviewed the features one by one.

### 10. False alarms per day heard, calibrated probability

- **We:** asked to fix the false alarm rate on days with missing sound; set the output as a probability that a person
  compares with jet and helicopter probabilities, with a removable yes/no; chose a calibrated probability.
- **AI:** wrote the rescore command and the per-day-heard rate; measured that the raw LightGBM output is not
  a usable probability; compared Platt scaling and isotonic regression on the out-of-fold detections; implemented Platt
  scaling and the Brier columns; rescored every run.
- **Checked:** 132 tests, among them a known shift that Platt must recover and a check that each fold is calibrated
  without its own seconds; the rescore changed no earlier column. **Not checked:** calibration on the extra hours, or per
  station.

### 11. Experiment log, whole-day labels, helicopter hours

- **We:** asked for every experiment to be documented in detail; chose to download helicopter hours as hard
  negatives and to count partly downloaded days by the share heard.
- **AI:** wrote the experiment record from the runs so far; made label tables whole days (checked on load);
  computed the helicopter passes from the flights and started their download.
- **Checked:** tests for a 6-hour day and for the helicopter pass and hour logic; the rescore after the change gives an
  identical results table. **Not checked:** whether the helicopter hours have sound (known when the compact files are
  built).

### 12. The 37 features written up for the report

- **We:** asked to keep the detailed list of the 37 features, with the reasons for the choices, for the report.
- **AI:** wrote their list (now in `report/4_data_and_preprocessing.md`) from the code: definition, reason and status (measured or reasoned) of
  each feature and setting, what LightGBM used, the direction ablation, limits.
- **Checked:** every definition against `features.py` (two details added: `n_lines` counts local peaks in 60 to 400 Hz;
  the elevation is read on the strongest direction of the DOA correlogram). **Not checked:** the band edges and
  thresholds remain untuned.

### 13. Extra hours, first CNN, experiments 2 to 7 and 11

- **We:** approved the program of the night (extra hours, LightGBM with them, the CNN with 3 seeds and without extra hours,
  flights and meteo of June to August 2025 only); chose to leave the first approach's held-out days out of training.
- **AI:** wrote the extra-hours build, the CNN inputs (packs), the CNN, its Kuma jobs and the `score`
  command; ran the build, the downloads and 11 CNN runs on Kuma, then experiments 5, 6, 7 and 11 (in the plan, run
  early because the GPU was free); scored and recorded every run; compared runs on the seconds both scored when a window
  change scores different seconds; wrote the experiment entries. Verdicts are left to us.
- **Checked:** 137 tests; the shared sampler draws exactly the seconds it drew before; pack checksums on Kuma; that no
  probability is rounded to 1 (the 60 s window's collapse at 1 false alarm per day is real). **Not checked:** which
  events are the very confident false alarms of the 60 s and wide runs; a second seed for any change.

### 14. Comparison of the two evaluations; causes of the CNN's false alarms

- **We:** asked how the two evaluations differ and whether ours is too lenient; raised that aircraft without ADS-B
  count as false alarms; asked what causes the false alarms in our data.
- **AI:** compared the two scoring rules from the notes of the first approach and `evaluation.py`; checked which
  of our test and validation days fall in the first approach's study weeks; analysed the CNN's 358 validation false alarms
  (experiment 12) with two scripts in `scripts/analysis/v2/`.
- **Checked:** the first approach's operating points match its cross-validation numbers × 24 h; passages end when the
  aircraft leaves 5 km or drops below 5° (`labels.py`). **Not checked:** what the unexplained alarms really are (no
  spectrogram looked at yet); the code of the first approach itself (only its notes).

### 15. Planning session on the whole pipeline, common scoring

- **We:** answered four rounds of questions on every stage of the pipeline; agreed on one evaluation for the two approaches; chose
  the common rule, the winter validation days, summer 2025 for training, the order and the rules of the experiment loop;
  asked whether the results were honest, which led to the checks of experiment 17.
- **AI:** read the repository of the first approach (read only) and wrote an audit; ran its delivered model on the sound of the second one;
  added the grouping of alarms to the scoring; wrote the scripts and entries of experiments 13 to 17; ran a second seed at 16
  passes on Kuma; downloaded the winter days and the summer 2025 hours and checked their sound; proposed an answer to each
  question of the planning session.
- **Corrected along the way:** an early side-by-side table suggested that the first approach's model was better on pistons, from 3 to 5 km and
  at Sauverny; on the same days it is not. "Passages the station cannot hear" was too strong: the CNN finds 40% of those with
  no visible sign. Smoothing and the average of 3 seeds help more than the AI first said.
- **Checked:** tests of the alarm rules on hand-made scenes; the old rule still gives 0.7396 for `cnn`; no training day within a day
  of a scored day or a test day; the first approach's model at its own threshold finds 82% of the passages on our days, close to what
  the first approach reports. **Not checked:** whether the data or the network explains the gap (crossed test, done later: experiment 26).

### 16. Start of the experiment loop, new reference models

- **We:** gave the go for the plan; the split rule, the alarm rule and the keep rule were decided in the planning session.
- **AI:** drew the 17 winter days into the folds, built their data, made the common alarm rule the default, added
  the score per station and the keep rule to the comparison, scored the 23 earlier runs again, trained LightGBM on the laptop and
  the CNN with 3 seeds on Kuma, and wrote the analysis of what the CNN misses (experiment 18).
- **Checked:** 153 tests; same test days and unchanged folds for the 44 earlier days; at least one full day between
  training, validation and test days; the new sound files equal the earlier ones where both exist; on the 44 earlier days the new CNN
  scores the same as the old one. **Not checked:** whether the far and low pistons can be heard at all.

### 17. Summer 2025, holes in the flight data (AI working alone for an afternoon)

- **We:** gave autonomy for the afternoon; decided to remove the hole of 2025-11-18; asked for a fixed way of
  developing (design, tests first, review).
- **AI:** built the summer hours without VLF, found the holes in the flight data while checking them, wrote label
  rule 5, scored every run again, trained two seeds on Kuma, and ran two review agents on the code.
- **Found by the review:** a wrong count in the data report, two rules without a test, a background computed before bad hours
  were dropped, and a keep rule that could not conclude with two seeds. All fixed, with a test each.
- **Checked:** without `summer = true` a run trains on the same days as before; the new label rule only turns negative seconds
  into don't-care. **Not checked:** the 64 days' holes one by one (the two longest of summer and 2025-11-18 were).

### 18. The experiment loop, experiments 20 to 31 (AI working alone)

- **We:** set the plan and the rules beforehand, gave autonomy for the day; kept the verdicts and the final model for ourselves.
- **AI:** wrote, tested and ran every experiment: signs of the passages, VLF, 1 Hz and direction inputs, 60 s window,
  sequence network, the network of the first approach on the new data, averaged weights, two-stage model; 49 trainings of five folds on Kuma; wrote
  the entries of the record. It chose by itself to add the experiments on steadier training and overfitting.
- **Went wrong and fixed:** two jobs out of GPU memory; one fold whose output was stuck at one value, traced to the dense layer of
  the network; transfers cut when too many connections were open.
- **Checked:** every network gives the same weights as before when its new settings are off; the sequence network never reads the
  future; no model sees the absolute azimuth; the network of the first approach has the 48,289 weights of the original; 201 tests. **Not checked:** the
  closed test days; whether the gains hold on a fourth seed.

### 19. Experiments 32 to 47 (AI working alone for a night)

- **We:** fixed the average of four networks as the reference, discussed and approved the plan (aim at the weak points, keep rule
  on 3 seeds), had the idea of using the sound itself, and asked for the recordings of the false
  alarms to listen to. Kept the verdicts, the final model and the opening of the test days for ourselves.
- **AI:** wrote, tested and ran the experiments: 114 runs of five folds (65 different changes, 158 GPU hours on slices of H100, plus 9 hours of cancelled jobs), two downloads
  (1,500 ordinary hours; about 900 clips of raw sound), one review by two agents; wrote the entries of the record.
- **Wrong and corrected:** the AI first announced a gain of 0.033 for two stations listening together; it came from the rule that counts nothing between
  5 and 10 km, and vanished with strict labels. It also said that many false alarms had a jet nearby; random moments have as many. The share of false alarms that
  are unknown aircraft at 1 per day moved from 42% to 19% with another model: only the value at 5 per day (about 29%) is stable.
- **Checked:** with every new setting off, both networks give the same weights as before, to the bit; no training day is a validation or a test day, read from the
  saved runs; the form of the final model was written down before its networks had finished training. One part was changed after the result was read: without the direction maps in the
  sequence networks, 0.906 became 0.910. **Not checked:** the test days, still closed; the false alarms by ear.

### 20. Experiments 48 to 53, choice of the final model

- **We:** approved the list of trials, asked the question of the CRNN, and chose the final model: the average of two sequence networks and two window CNNs (0.910 on the validation days), without the
  answer 30 s later.
- **AI:** wrote, tested and ran the trials: 6 runs of five folds (30 networks, 51 GPU hours on slices of H100), two analyses without training (short passages, broken tracks); wrote the entries of the record.
- **Went wrong and fixed:** a scoring on the laptop was stopped for lack of memory and was done on Kuma instead. While the results were joined, the tables of experiments 52 and 53 were mixed; seen by
  reading the result again, and rebuilt.
- **Checked:** with the new settings off, the networks keep the same weights as before. **Not checked:** the CRNN and the hidden maps have one seed only; the 17 passages that rest on one position or none
  were not looked at one by one.

### 21. The test days, scored once

- **We:** asked for the scoring, and chose to report the whole curve instead of one operating point, before the days were opened.
- **AI:** wrote `final_test.py` and its tests, built the inputs of the test days, froze the thresholds and the calibration on validation days, ran the detections and the scoring on Kuma, drew the figures
  and wrote experiment 54. A second agent checked the scoring code on validation days before the run; its two serious findings (the scoring could be run twice from another folder; a missing station-day
  passed in silence) were fixed first.
- **Checked:** the detection code gives again the saved detections of a validation fold; the inputs come out identical for 4 known station-days; a separate count agrees on a validation fold; a full rehearsal
  on validation days. **Not checked:** the labels of the test days by ear or by eye.

### 22. Report and slides

- **We:** confirmed that the supervisors lifted their rule against AI in the text of the report, asked for a full draft of the report and for the slides of the presentation at IAV, agreed that the
  appendix says that the text was drafted with the AI, and chose the language and the format.
- **AI:** read the slides of the course and the result tables; wrote the draft of the report (text, two figures, tables, appendix), the slides with their speaker notes, and the scripts of the figures.
- **Checked:** every citation and reference has its target; the numbers come from the result tables; the slides were looked at one by one. Two other agents then compared the report and the
  slides with the record and the tables, and what differed was corrected (two shares of the two-station test came from an older model; some sentences said more than the results). **Not checked:** the report was not compiled on our side, so the limit of 4 pages is an estimate; the authors have to review the whole text.

### 23. Last check before the submission

- **We:** asked for a check of the repository against the instructions of the course, and for the removal of what is confidential or not part of the submission.
- **AI:** compared the main numbers of the report with the result tables; checked the links and the citations; removed the quotes of a meeting with IAV and an unfinished version of the slides;
  reworded the notes that were meant for the group only.
- **Not checked:** the runs were not done again, and the report was not compiled by the AI.

## The two approaches in one repository

- **We:** asked for one repository organized by phase (`v1`, `v2`) with the best results and every test easy to find, one story told by the group, every useful piece of information in it and the personal notes taken out. We kept the choice of
  the final model and the opening of the test days.
- **AI (several agents at the same time):** merged the two histories; renamed the packages `acras_v1` and `acras_v2` and sorted every file into `v1` and `v2`; merged the records, the data summaries, the rulings and the runbooks; wrote
  [`2_what_worked_what_failed.md`](2_what_worked_what_failed.md), the second approach's parts of the root `README.md`, the comparison of the two approaches (§10 of the record), the loader of the final model (`src/acras_v2/final_model.py`), the tables of
  `artifacts/tables/v2/` other than `runs.csv`, and the figures `v2_*.png` and `v1_to_v2_steps_same_days.png`. It scored both approaches step by step on the 26 common days (`steps_on_common_days.py`); nothing was trained for it.
- **The dates of the work were left out of the merged documents**, at our request; the steps are given in their order. The dates are in the git history and in the tables that the runs write themselves.
- **Wrong and corrected:** a first version of the story said that three more weeks of data had improved the CNN of the first approach. Six trainings of it average 0.848, against 0.847 for one training before: no clear gain (§4.5). A second version said that the number of passages and the labels alone explained the ceiling; a review by another agent found that
  the preprocessing and the training are in the same test, and the text was corrected.
- **Checked:** the code of the first approach did not change, except its package name, the paths it cites, one message and the names of two figures; every number of `experiments.csv` is written in its entry of the merged record; 200 numbers of the new tables against `runs.csv` or the record, 192 equal and 8
  explained (`checks.csv`); the step-by-step scores give back those of entry 26. **Not checked:** the commands of the runbook from an empty data folder; the jobs of the GPU cluster after the renaming; the
  merged documents, read in full by us.
