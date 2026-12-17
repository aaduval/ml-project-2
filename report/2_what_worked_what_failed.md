# What worked, what did not, what is left

For the two approaches of the project together. The results come from the
[experiment record](3_all_experiments.md): "§4.8" is a section of it, "entry 26" an experiment of the second approach. The reasons of the choices are in the
[rulings](5_decisions.md) (R1 to R92), the words in the [Terms](../README.md#terms).

**v1** is the first approach, **v2** the second. Every test of both, one line each, with its verdict: [`all_tests.csv`](../artifacts/all_tests.csv). The best of each phase: [`1_best_results.md`](1_best_results.md).

1. [What worked, what did not](#1-what-worked-what-did-not)
2. [What the experiments taught](#2-what-the-experiments-taught)
3. [The plan of the second approach, step by step](#3-the-plan-of-the-second-approach-step-by-step)
4. [Known limits](#4-known-limits)
5. [What is left to do](#5-what-is-left-to-do)
6. [Ideas not tried](#6-ideas-not-tried)
7. [Note: the trains at Tannay](#7-note-the-trains-at-tannay)

## 1. What worked, what did not

**Two measures that never mix.** The first approach counts the share of core passes found at one threshold (`recall_core`), on validation days and then
on test folds. The second one uses a score, the mean share of passages found at 1, 2, 5, 10 and 20 false alarms per station-day, on validation days. A gain of one
table line is only compared with gains of the same measure (§10.0). Intervals are 95%.

### 1.1 What worked

| Change | Gain | Measured with | Reference |
|---|---|---|---|
| **First approach** | | | |
| A CNN in place of boosted trees on hand-made features | 0.715 to 0.847 | `recall_core`, test folds, 26 weeks; false alarms 1.05 and 0.86 per hour | §4.1 |
| The same on days never used | 0.507 to 0.808 | `recall_core`, 4 held-out days, 73 passes; 0.51 and 0.60 false alarms per hour | §4.13 |
| A finer search of the threshold | 0.781 to 0.847 for the CNN. It uses the false alarms that the limit allows (0.55, then 0.86 per hour): the network is the same | `recall_core`, test folds | §4.1, §5 |
| An azimuth that says nothing about the site | no score: it removed a leak of the true direction through tied and empty bins | checked on 31,445 windows | §5, R36 |
| One fixed final check on test folds | it refused three gains of validation days that did not hold (table below) | test folds, read once | §3.4, §4.8, §4.12 |
| **Second approach** | | | |
| **New data, labels, preprocessing and training, with the same network** | **+0.188** (0.142 to 0.231), 5/5 folds | score, 26 common days | entry 26, §10.3 |
| Extra hours: every hour with a propeller or a helicopter on the other days (passages, negatives and days together) | +0.079 (0.059 to 0.103) for the CNN, 5/5; nothing for the boosted trees. +0.105 under the first alarm rule | score, 44 days | entry 3, `runs.csv` |
| A CNN in place of boosted trees on 37 features | +0.090 (0.074 to 0.112), 5/5 | score, 61 days | entry 18 |
| A new network with its own inputs, which keeps the position in frequency | +0.069 (0.045 to 0.097) over the first network, on the same data. Averaging the position away costs 0.020 | score, 26 common days; 44 days | entries 26, 5 and 18 |
| Averaged weights, for the sequence network | +0.017 (0.011 to 0.024), 5/5 | score, 61 days, 2 seeds | entry 27 |
| 1 Hz bins for the window CNN | +0.011 (0.003 to 0.019), 4/5; replaced later by the logarithmic frequencies | score, 2 seeds | entry 29 |
| Passage weights: the clearest seconds count more | +0.017 (sequence network), +0.018 (window CNN) | score, 3 and 2 seeds | entry 37 |
| Logarithmic frequencies | +0.012, +0.013 | score, 3 and 2 seeds | entry 38 |
| Harder examples with a long training | +0.012 with 32 passes, +0.006 more with 64 | score, 3 seeds | entry 46 |
| Twice the filters, once the examples change at each pass | +0.007 (0.001 to 0.011), 4/5 | score, 3 seeds | entry 46 |
| Full direction maps, for the window CNN only | +0.022 (0.013 to 0.031), 5/5 | score, 2 seeds | entry 44 |
| Averaging two families of networks | two window CNNs and two sequence networks at 1 Hz: 0.862, against 0.828 to 0.838 for one of them | score, 61 days | entries 29 to 31 |
| A mean over the last 30 s | +0.014 to +0.023 on the models of entry 31, +0.009 on the final one | score, 61 days | entry 31, `averages.csv` |
| A calibrated probability (Platt scaling) | Brier score 0.036 to 0.0096 for the boosted trees; the order of the seconds does not change | 44 days, each fold corrected by the others | entry 1f |
| An answer 30 s later | +0.009 to +0.015 for one network, +0.006 for the final average. **It works and is not adopted** | score, 2 and 3 seeds | entries 45 and 47 |

Put together, the recipe gives the final model: **0.910** against 0.877 for the reference before it, +0.032 (0.026 to 0.041), 5/5 folds, on the 61
validation days (entry 47).

### 1.2 What did not work

| Change | Result | Measured with | Reference |
|---|---|---|---|
| **First approach** | | | |
| Average of the CNN and the boosted trees | +0.035 on validation, **+0.009** on test folds (p 0.44) | `recall_core` | §4.6, §4.8 |
| Networks with memory (CRNN), three versions | +0.006, +0.031 and +0.038 on validation; the one checked on test folds gives **+0.006** (p 0.73) | `recall_core` | §4.7, §4.8 |
| Training again on all its own false alarms | +0.041 on validation, **+0.002** on test folds (p 0.72) | `recall_core` | §4.12 |
| Training again on its false alarms made by jets | +0.020 on validation; test folds read later, for information only: 0.841 against 0.853 | `recall_core` | §4.12 |
| Channels for how the sound direction moves | -0.018 on validation | `recall_core` | §4.12 |
| A channel for the usual background of the station | -0.006 on validation | `recall_core` | §4.12 |
| Smoothing the output, minimum lengths | +0.009 at best on validation, under the 0.01 that was asked | `recall_core` | §4.6 |
| One threshold per station | 0.858 to 0.833 on validation | `recall_core` | §6.4 |
| Three more study weeks | no clear gain: 0.848 on average over six trainings, against 0.847 for one training before, on other test passes. The 0.869 of the delivered training is the highest of the six | `recall_core`, test folds | §4.1, §4.5 |
| **Second approach: data and examples** | | | |
| 852 more passages of summer 2025 | +0.005 (-0.002 to +0.014) | score | entry 19 |
| Leaving out the passages without any visible sign | -0.010 (-0.019 to -0.003) | score | entry 20 |
| Pistons weighed 3 times more | -0.026 (-0.037 to -0.017): more pistons, fewer turboprops | score | entry 21 |
| 1,395 ordinary hours, most with a jet | +0.003 (-0.002 to +0.007) | score | entry 42 |
| Learning from its own false alarms | -0.017 (-0.029 to -0.010); leaving out the doubtful ones, -0.001 | score, 1 seed | entry 35 |
| **Second approach: inputs** | | | |
| Three direction numbers, for the CNN | 0.002 better without them: no effect | score, first alarm rule | entry 6 |
| The very low frequencies (0 to 40 Hz) | +0.005 (-0.007 to +0.014), nothing on top of 1 Hz | score | entries 22, 29, 30 |
| Windows of 10 and 60 s | 10 s loses 0.022; 60 s is level with 30 s once the network is repaired | score | entries 7, 18, 24, 27 |
| Hand-made lines and families of harmonics | -0.003, -0.005 | score, 1 seed | entry 38 |
| Bands of 1%, stacked harmonics | between -0.006 and +0.004 | score, 2 seeds | entry 38 |
| Direction maps for the larger sequence network | -0.005 (-0.011 to +0.004) | score | entry 44 |
| The eight microphones taken apart | the faint pistons do not come out of the raw sound either | separation from empty moments | entry 41 |
| **Second approach: networks and training** | | | |
| Eight settings of the sequence network | -0.012 to 0.000 | score, 1 seed | entry 33 |
| Learning rate that goes down to 0, 4 or 16 passes on the same examples, dropout | -0.016 to +0.001 on the sequence network that was kept | score | entry 30 |
| GRU, attention | +0.001, -0.011 | score, 1 seed | entry 39 |
| Side tasks (other aircraft, distance) | +0.005 at first, +0.001 on the final inputs | score, 3 seeds | entry 36 |
| Focal loss | -0.003 | score, 1 seed | entry 37 |
| Four times the filters | -0.002 (-0.009 to +0.003) | score, 1 seed | entry 46 |
| A larger window CNN, with the new recipe | +0.003 (-0.001 to +0.008) | score, 2 seeds | entry 50 |
| Direction maps hidden half of the time, sequence network | +0.002 (-0.005 to +0.010) | score, 1 seed | entry 51 |
| A CRNN with the new recipe | -0.007 (-0.015 to +0.002), and -0.013 after the 30 s mean | score, 1 seed | entry 52 |
| 128 passes in place of 64 | -0.008 (-0.013 to -0.002) | score, 2 seeds | entry 53 |
| **Second approach: after the network** | | | |
| A second stage that judges the first one | -0.051 and -0.039 second by second; on whole alarms, 0.007 under a plain 30 s mean | score | entry 28 |
| Two stations that listen together | +0.035, then **-0.005** once the alarms for aircraft between 5 and 10 km are counted | score | entry 32 |
| A threshold that follows the last hour | every setting loses | score | entry 40 |

Both approaches tried to train on their own false alarms and to use a network with a GRU; the second knew that the first had not kept them. Neither did.
One caveat on the networks with memory: the final checks look at about 1 false alarm per hour. At 1 to 20 per day, the two best CRNNs of the first approach were above its CNN on the test folds (0.559 and
0.557 against 0.510, one training each, not tested).

## 2. What the experiments taught

- **What surrounds the network first, the network second.** Three attempts to improve the first CNN gave nothing that could be proven. The same network with the new data, labels,
  preprocessing and training gains 0.188 (entry 26). Without the extra hours, the new CNN is hardly better than boosted trees (0.732 against 0.713, common rule).
- **The best of several tries is partly the luckiest one.** Three changes of the first approach gained 0.031 to 0.041 on validation days, with about 330 passes, and 0.002 to
  0.009 on the test folds (§4.8, §4.12). Hence the rule of the second one: the interval of the gain above zero, 4 folds of 5, and a second seed.
- **The best training of a series flatters.** The 0.869 of the first approach's CNN is the highest of six trainings; about 0.85 is the fair number (§4.5).
- **A threshold does not travel.** Chosen at quiet Sauverny, it gives 8.5 false alarms per hour at Tannay; chosen in winter, 2.5 per hour in summer. The share of
  passes found holds better than the false alarms (§4.3). A new station needs days of its own to choose its threshold.
- **Small sets say little.** On 73 held-out passes the share found is known to about ±0.09 (§4.13).
- **A score belongs to its rules.** On the same 26 days, the new CNN gets 0.742 or 0.798 and the first one 0.404 or 0.533, only because of how the alarms
  are grouped and matched (entry 16).
- **Accuracy says nothing here.** About 1.5% of the seconds are positive, so a detector that always says no is right more than 98% of the time. This is why we count
  passages and false alarms per day.
- **Measure the noise first.** In the second approach, trainings that differ only by the seed are usually within 0.01 (entries 1b, 2, 18, 30), 0.02 for the first network rebuilt (entry 26). In the first one, six trainings of the
  same CNN give 0.838 to 0.869 on the test folds (§4.5), as much as the gains that were looked for.
- **What overlaps is not always the cause.** In the first approach 76% of the false alarms overlap a jet or a helicopter, but the sound points at one for 26% only (§6). The
  next point is the same lesson in the second one.
- **Compare with random moments.** A jet is within 5 km in about a third of the false alarms at 5 per day. It is also there in 37% of the random moments, so it
  is not the cause (entry 43).
- **Ask where a large gain comes from.** One of the largest gains, +0.035, came from alarms that the rule does not count (entry 32).
- **A conclusion holds for the setting it was tested in.** Twice the filters was worth nothing with 8 passes on the same examples, and 0.007 to 0.011 once the examples
  changed at each pass (entries 33 and 46). The direction maps help the window CNN and cost the larger sequence network (entry 44).
- **Look at the outputs, and not only at the score.** One bad fold out of five hid a flaw of the network: 19,724 seconds with the same output (entry 24).

## 3. The plan of the second approach, step by step

The plan that the second approach followed, with its results. The code and the entries cite its steps. Choices and evidence: R59 to R92. **The rules of step 3 were set before
the experiment loop.** Until then, every run of consecutive seconds above the threshold was an alarm, one second was enough to detect a passage, and a change was
kept when its gain passed the noise between seeds on at least 4 of the 5 folds.

### Goal

A detector that gives, every second and for each station, the probability that a propeller aircraft is within 5 km and at
least 5° above the horizon. One model for both stations (Sauverny ACRAS1-8, Tannay ACRAS2-8), from SONIC data only.
The probability is always the output: a person compares it with the jet and helicopter probabilities of other models.
A yes/no decision above a threshold is an optional extra that can be switched off. So the probability has to be
calibrated (a 0.7 must mean a propeller about 70% of the time), which the raw LightGBM output is not (R81).

The main figure is the detection curve of each model on one graph: passages detected (%) against false alarms per station-day (log
scale). IAV asked for it: the x axis of their sketch is the number of false alarms per 24 h, from 1 to 1000. IAV does not want the absolute
azimuth as an input; its change over time is fine.

Left for later: a detector class fed live and a demo for IAV, the 4-class classifier, weather inputs, the summer to winter test.

### Step 1: data

| Task | Detail | Needs network |
|---|---|---|
| Labels of the 60 days with the 5° rule | New folder `data/v2/labels_elev5`; the old labels stay, to report recall on all passages within 5 km | no |
| Download of the extra hours | 7,901 passages (1,536 pistons) on 402 days, 6,046 station-hours, about 5 h, 32 GB on disk but about 150 GB of network traffic (the API sends uncompressed JSON). Hours with a piston first (about 1.2 h, 36 GB of traffic). Then 554 hours (786 passages) of days without sound in the noon probe. One request at a time | yes |
| Helicopter hours | Hard negatives: every hour with a helicopter within 5 km, same rules as the extra hours, hours already downloaded skipped | yes |
| Labels of the extra hours | Same rule, always for the whole day (flights are complete): false alarms per day are counted against it | no |
| Sensor fault check | An extra hour is dropped if its median level between 400 and 800 Hz is above -87 dB (our faulty Tannay days: about -80; the days we keep: below -94) | no |
| Compact files | One byte per value, 1 Hz bins and direction, downloaded hours only. The 5 Hz version is computed from them | no |
| Copy to Kuma | About 12 GB at 5 Hz, 32 GB at 1 Hz | yes |

Days left out of training: 4 Tannay station-days with a sensor fault, and the 4 days next to a test day (2025-08-28,
2026-01-09, 2026-02-26, 2026-08-20). 44 training days remain, with about 1,200 passages.

### Step 2: preprocessing

| Setting | Default | Support |
|---|---|---|
| Frequency range | 40 to 800 Hz | measured |
| Background | minus the median of the past 10 min, per bin, updated every minute | measured (5 to 60 min are equivalent) |
| After a gap | at least 5 valid minutes in the past 10 | measured (cost) |
| Frequency detail | 5 Hz bands for the CNN; 1 Hz for the tonal features | measured on a simple score |
| Scale | divided by 10 dB, same for every band | reasoned |
| Direction | elevation, azimuth speed, peak strength; never the raw azimuth | measured |
| VLF | left out | measured on a simple score |
| Window | the last 30 s | reasoned, experiment 7 |
| Positive seconds | a new random fifth at each training pass | reasoned |
| Balance | 3 negatives per positive (25% loud, 25% with a jet or helicopter nearby, 50% random), none in the loss | reasoned |

### Step 3: rules for the experiments

- **Folds:** 5 groups of whole days, both stations together. Every run is scored on all five. The extra hours are always in
  training. For each fold, training days and extra hours next to one of its validation days are left out.
- **Alarms** (common rule, R85 and R86): alarms at most 5 s apart are merged, those under 3 s dropped, each
  counted once. An alarm detects a passage when it touches it, with 10 s of tolerance. No smoothing while models are compared.
- **Deciding score:** mean share of passages detected at 1, 2, 5, 10 and 20 false alarms per station-day. Also recorded:
  the Brier score of the calibrated probability (each fold calibrated on the other four), average precision, the full detection curve as far as it goes, and recall per station, engine and distance.
- **Our own noise** is measured first: the basic CNN is trained with 3 seeds.
- **A change is kept** if the 95% interval of its gain excludes zero (bootstrap over validation days, both stations drawn
  together), if at least 4 of the 5 folds improve, and if no station loses more than 0.03. Under a gain of 0.02, a second
  seed decides. A change that is kept becomes the base of the next experiments.
- **One change at a time**, with the same seed as the parent run, so that both see the same examples.
- **Test days** are scored once, after the freeze, for the best model of each family only. They choose nothing.

**Record.** Each run has a config file in `src/acras_v2/resources/runs/` and one line in `artifacts/tables/v2/runs.csv`, written by the run itself:
name, question, parent run, the one change, commit, data version, seed, duration, scores. We add the verdict.
The [record](3_all_experiments.md#11-second-approach-all-the-experiments) tells the story: question, result, decision.

### Step 4: the experiment loop

Look at where the model fails, change one thing aimed at that failure, measure on validation, keep it only if the gain is
clear, start again from the new base. At the end, average several models, then open the test once.

| Step of the loop | Experiment | Aimed at |
|---|---|---|
| 0 | New references: the 17 winter days spread over the folds; CNN with 3 seeds, LightGBM. **Done:** CNN 0.811, 0.817, 0.814; LightGBM 0.721 (experiment 18) | a fairer measure |
| 1 | Summer 2025 in training (852 usable passages, 153 pistons). **Done, not kept:** +0.005, interval -0.002 to +0.014 (experiment 19) | pistons |
| 2 | Passages with no visible sign left out of training. **Done, not kept:** -0.010 (experiment 20) | cleaner learning |
| 3 | Pistons weighed 3 times more. **Done, not kept:** -0.026 (experiment 21) | pistons |
| 4 | VLF in the 5 Hz CNN, with a "missing" signal. **Done, not kept:** +0.005, interval -0.007 to +0.014 (experiment 22) | unknown |
| 5 | 1 Hz alone. **Done:** +0.011 on the CNN, passes the rule (experiment 29); +0.004 on the new base, not kept (experiment 30) | pistons, tonal lines |
| 6 | VLF and 1 Hz together. **Done:** the VLF adds nothing to 1 Hz (experiment 29) | pistons, tonal lines |
| 7 | Full direction maps in place of the 3 series. **Done, not kept:** +0.009, interval above zero but 3 folds out of 5 (experiment 23) | far and low aircraft |
| 8 | 60 s window. **Done, not kept:** no gain, also once repaired (experiments 24 and 27) | far and low aircraft |
| 9 | The network of the first approach on the new data. **Done:** three quarters of the lead of the first new CNN come from data, labels, preprocessing and training, one quarter from the network and its inputs (experiment 26) | what makes the difference |
| 10 | TCN with 60 to 120 s of context, then a two-stage model. **Done:** the TCN is level with the CNN (experiment 25) and wins with averaged weights (experiment 27): **new base `tcn_average`**. Two-stage model not kept (experiment 28) | longer context |

**Stop** at the end of the list, or after 3 experiments in a row without gain. (This was reached after experiment 21, and the loop went on to the end of the list: R89.) The final stack is then trained with 3 seeds and
compared with the first reference. **Figures:** one detection curve per station. For information: the share of aircraft
detected that stay between 5 and 10 km.

### Step 4b: the new recipe

Goal: beat the fixed reference (0.877 with one station), above all at 1 false alarm per station-day. Aimed at two weak points: the
very sure false alarms, which force a high threshold, and the faint pistons.

| Order | Subject | What is tried |
|---|---|---|
| 1 | Two stations together | is the gain real once the don't-care ring (5 to 10 km) is counted? |
| 2 | False alarms | training on its own errors, or ignoring doubtful negatives; learning about jets, helicopters and distance too |
| 3 | New data | 1,500 hours without propeller, most of them with a jet |
| 4 | Harder passages | weakened, mixed with noise, partly hidden, frequencies moved |
| 5 | Preprocessing | lines alone, families of harmonics, logarithmic frequencies |
| 6 | Eight microphones | do they hear the pistons without any visible sign? small test |
| 7 | Settings of the TCN | eight settings, one at a time |
| added | Passage weights, focal loss | the closest seconds of a passage count more |
| added | Other memories | GRU and attention instead of the dilated convolutions |
| added | Later answer | the probability of a second given 15 or 30 s later |
| added | Threshold that follows the last hour | no training |

Rules: the keep rule of step 3 on **3 seeds** (2 for the window CNN), because many ideas are tried on the same 61 days. The score
after the 30 s mean is read next to it, as the final model has one. Each winner becomes the base of the next ones. The 12 test days
and the 4 held-out days of the first approach stay closed. Raw sound never leaves the laptop that downloaded it.

**Results** (experiments 32 to 47). Gains are on the mean share of passages found at 1 to 20
false alarms per station-day, as it is, against the base of that moment.

| Subject | Result | Kept |
|---|---|---|
| Passage weights | +0.017 (sequence network), +0.018 (window CNN) | yes |
| Logarithmic frequencies | +0.012, +0.013 | yes |
| Harder examples with 32, then 64 passes | +0.012, then +0.006 more | yes |
| Twice the filters (sequence network) | +0.007 | yes; four times: no gain |
| Direction maps, with harder examples | window CNN +0.022; larger sequence network -0.005 | window CNN only |
| Answer 30 s later | +0.009 to +0.015 | left open |
| Two stations together | -0.005 once the 5 to 10 km ring is counted | no |
| Own false alarms, focal loss, side tasks, lines, harmonics, 1% bands, GRU, attention, TCN settings | -0.017 to +0.005 | no |
| 1,395 ordinary hours, summer 2025 | +0.001 to +0.004 | no |
| Threshold that follows the last hour | loses | no |
| Eight microphones | the faint pistons do not come out | no |

Final model, two sequence networks and two window CNNs, 30 s mean: **0.910** against 0.877; 85.7% of the passages at 1 false alarm per
station-day against 79.9%. With the late answer: 0.916.

What is still to be decided is in [section 5](#5-what-is-left-to-do).

### Experiments planned before the loop

| #    | Question                                                              | Runs                                                       |
| ---- | --------------------------------------------------------------------- | ---------------------------------------------------------- |
| 1    | How far do simple models get?                                         | constant, one tonal feature, logistic regression, LightGBM |
| 2    | Does a basic CNN on 5 Hz bands beat them, and how noisy is it?        | CNN with 3 seeds                                           |
| 3    | Do the extra passages help?                                           | CNN and LightGBM with and without them                     |
| 4    | Is 1 Hz better than 5 Hz?                                             | CNN at 1 Hz, wide first layer                              |
| 5    | Does keeping the position in frequency help?                          | CNN that averages over frequency                           |
| 6    | What does direction add?                                              | CNN and LightGBM without direction                         |
| 7    | Which window?                                                         | 10 and 60 s                                                |
| 8    | Does training on its own false alarms help?                           | second training with them added                            |
| 9    | Does mixing loud noise into passages help with covered aircraft?      | CNN with mixed examples                                    |
| 10   | Do log-spaced frequencies help?                                       | CNN on log-spaced bands                                    |
| 11   | Are model size and learning rate right?                               | small search on LightGBM and on the CNN                    |
| free | Do smoothing the detections, or averaging LightGBM and the CNN, help? | no training                                                |
| free | Which features carry the information?                                 | rank the 37 alone (no training), then one group removed at a time |

Planned after these, if time allowed: negative ratio (1:1, 1:10), background length (5, 10, 30 min), passages not heard left out of
training, piston weight, rotated azimuth, raw azimuth per station (a detector adapted to one site,
reported as such; not a default unless IAV accepts absolute direction).

### Step 5: final scoring

**Done (entry 54, R92):** 0.889 on the 12 test days (0.812 to 0.939), against 0.910 on validation. The whole curve was kept in place of one operating point. The days are used up: no choice may follow
from them. The plan as it was written:

1. Freeze the best run of each family, chosen on validation.
2. The calibration (Platt scaling) is fitted on all validation detections of the frozen run, before the test days are
   opened. On test days: the Brier score of the calibrated probability, once.
3. The operating point is chosen on the validation curve, looking at the trade-off over many false alarm rates
   (or uses IAV's limit if they give one). Its thresholds are fixed before the test days are opened.
4. The five fold models score the 24 test station-days, each with its own threshold. Report the mean and the spread, with
   a bootstrap over test days, with and without Tannay on 2026-04-25 and 2026-04-28 (50 Hz hum).
5. Two graphs: every run on validation; the best of each family on test.

## 4. Known limits

"Not done" means that the record has no result for it.

### Limits of the data and the labels

- **Aircraft without ADS-B count as false alarms.** At 5 per station-day, 27 to 29% of the false alarms are estimated to be aircraft that the
  flight data does not know (entry 43). Clips of the sound were made for this, and nobody has listened to them yet.
- **One side of each station is blind.** The flight data stops 8.1 km to the west of Sauverny and to the east of Tannay. A propeller between 8.1 and
  10 km on that side is not seen, and its seconds can be labelled negative. It is about 6% of the ring from 5 to 10 km.
- **Ghost positions.** The flight data sometimes repeats an old position with a new time: the aircraft seems to jump back towards the station and
  makes a short false passage. Ignoring the objects on the ground removed 8 of them. In the 60 days chosen first, 72 of 2,013 passages (before the 5°
  rule) start less than 3 min after the same aircraft left the zone, and 52 last less than 10 s. Some are real (an aircraft that circles), some are
  ghosts. Entry 48 counts 17 passages of 1,422 that rest on one position or none. A fix, not done: drop the positions that contradict
  the speed and the track that the aircraft reports.
- **Little variety.** About 55% of the extra passages are PC-12s, so most of what the networks hear as "a propeller" is one type of
  turboprop on one kind of path.
- **The same aircraft are in training and in test.** This is normal for a fixed station. Aircraft seen in training are found more often: 86% against 76% at 5 false alarms per
  station-day, but the two groups also differ in engine and distance (entry 18).
- **Aircraft low on the horizon and far away are the hard ones, for both.** First CNN, held-out days: 0.77 of the passes within 3 km, 0.29 from 3 to 5 km (§4.13). Final model:
  0.958 for turboprops, 0.750 for pistons, 0.483 between 5 and 10° (entry 47).
- **Tannay is harder for the first approach** (louder background, more jets): 42 of 55 held-out core passes against 17 of 18 at Sauverny (§4.13). The final model is level: 0.915 and 0.903.
- **The fault at Tannay** (spring 2026, July to August 2026) removes many of its days: the three study weeks added last are mostly Sauverny data.

### Known flaws in the training files and the training

They concern the second approach.

- **Two nearly silent hours are still in the training:** Sauverny, 2026-04-22 at 05h and 2026-07-30 at 06h (about -119 dB). They were built before the rule that drops an
  hour under -105 dB.
- **Background after a dropped hour.** 57 extra hours were dropped (54 faulty, 3 with a dead microphone). In the files, the background of the first minutes after
  them still comes from the dropped hour. The code is corrected, the files are not rebuilt.
- **Tannay, 2025-08-07 at 23h,** has sound and no flight data at all.
- **Two passages that touch are weighed as one** (entry 37): 3% of the passages, 5% of the pistons. `closeness_weights` sees the distance of the nearest
  propeller only, so a far piston right after a close turboprop gets little weight. An exact version needs the distance of each aircraft, from the
  tracks, as in `signs.py`.

### Limits of the scores

- **All the scores but one are validation scores.** The thresholds are chosen on the scored days, and 98 settings were scored on the same 61 days. On the 12 test days the final model gives 0.889
  instead of 0.910; with 12 days the interval (0.812 to 0.939) holds both values, so the size of the loss is not known well (entry 54).
- **More false alarms than aimed at on new days.** Thresholds read on the validation days give 1.3 to 1.6 times the rate they aim at on the test days (entry 54).
- **Transfer is not measured for the second approach.** The summer to winter test was planned and not done, nor training on one station and testing on the other.
  For the first approach it is (§4.3): the false alarms get out of control, up to 8.5 per hour.
- **Calibration** was checked on all the seconds together, not per station. The final average has its own correction since R92 (Brier score 0.0040 on the test days).
- **The gap around validation days** (entry 1d) was to be tested again with the extra hours. Not done.
- **The detector does not run live.** `acras-v2 detect` reads prepared files. The class fed with SONIC messages and the demo planned for IAV are
  not done.

## 5. What is left to do

Nothing here needs a new training.

### 5.1 For the final model

The model is chosen, frozen and scored once on the test days (R92, entry 54): 0.889. Left:

1. **One network for a new day.** The five fold models were scored one by one. The loader (`final_model.py`) averages them on a new day, a form that was never scored. A user should take one fold
   with its thresholds (`artifacts/tables/v2/test_days/final_model.json`), or score the average on new days.
2. **New days for any further choice.** The 12 test days are used up. A change made from now on needs other days to be judged.
3. **The thresholds of a new place or season** have to be set on days of their own: they ring too often on new days (1.3 to 1.6 times the rate aimed at).

### 5.2 For the two approaches together

- **Aircraft between 5 and 10 km.** The first code of the common rule counts an alarm on them as false, the second leaves these seconds out. The same CNN goes from 44.6% to 56.7%
  (§10.3.5). One way has to be chosen, and `common_rule.py` or `evaluation.COMMON` changed (§10.4).
- **The first models on the 12 test days:** only on the 6 days outside their study weeks (R84).
- **The final model on the 4 held-out days of the first approach:** possible since it is frozen, and not done. The days are downloaded and prepared, apart from every training folder (local data). No model of the second approach was run on them.
- **More common days:** 43 of the 61 validation days can be used for both, 26 are (§10.5). No training needed.

### 5.3 Left open by the first approach

- **Planned and never run** (§4.11): a model that only reads the loudness, boosted trees with tonal features, networks that also learn jets and helicopters (the code exists, `x9_cnn3`, untested on real
  data).
- **The 14 unexplained alarms of the held-out days** have their spectrograms ready on the laptop and nobody has looked at them yet (§4.13).
- **One test fails on Windows** only, because it moves the time of a file by 1 ns and Windows rounds it to 100 ns (`tests/v1/research/test_typed_targets.py`).

### 5.4 For the partner

A class fed live with the messages of the stations, and a demo on a replayed window. Today `acras_v1.detector.predict` takes records from memory, and `acras-v2 detect` reads prepared files.

## 6. Ideas not tried

- **Which features matter:** rank the 37 features by how well each one alone separates positive from negative seconds
  (about 2 min, no training; a figure for the report); then remove each group in turn, as in 1c.
- **Raw azimuth, for one site:** add the raw azimuth and measure the gain per station, reported as a detector adapted
  to one site. Not a default: IAV does not want the absolute direction.
- **A window CNN that answers later.** `late` exists for the sequence network only (entry 45). A window CNN that judges the middle of its 30 s window, 15 s
  late, may gain too.
- **The weather as an input.** Three versions were planned (none, physical quantities only, everything) and dropped to make room for
  the CNN. The weather is downloaded, but the vertical profiles exist only since 2026-10-07.
  Older profiles could perhaps be taken from Open-Meteo directly; whether it covers them was not checked.
- **Length of the background with a network:** 5 to 60 min were compared on two simple scores only (R75).
- **Trains at Tannay.** The times of the trains that do not stop could be estimated between Nyon and Genève, to explain false alarms. How exact this would be is
  not known ([section 7](#7-note-the-trains-at-tannay)).
- **A cleaner rule for passages:** count one only if at least two positions were received during it (entry 48). It has to change in both codes.
- **A model with four classes** (no aircraft, jet, propeller, helicopter), one probability per class: the planned next step of the detector.

## 7. Note: the trains at Tannay

**Question:** can we know, for every day between August 2025 and November 2026, when trains passed the Tannay
station (Lausanne-Geneva line), to tag train noise in the ACRAS2-8 data?

**Method:** a research sub-agent (AI) downloaded file headers, the archive listing, one full day of
actual data and one GTFS feed, and checked the claims against them. Not re-checked by hand. Inferences are marked.

**Outcome:** per-train tagging was dropped (R63). Only stopping trains are recorded.

### Actual train times ("Ist-Daten", v2)

- Dataset page (last ~50 days, one CSV per day): https://data.opentransportdata.swiss/dataset/ist-daten-v2
- Archive (one zip per month): https://archive.opentransportdata.swiss/actual_data_archive.htm, file list at
  https://archive.opentransportdata.swiss/istdaten.php. Monthly archives go back to 2018-01. The v2 zips
  `ist-daten-v2-2025-08.zip` to `ist-daten-v2-2026-11.zip` all exist, 1.17 to 1.45 GB each, about 21.8 GB in total.
- Format: semicolon-separated CSV, documented at
  https://opentransportdata.swiss/en/cookbook/historic-and-statistics-cookbook/actual-data/
  - Stop: `BPUIC`, `HALTESTELLEN_NAME`, `SLOID`. Tannay = 8501015 / `ch:1:sloid:1015`.
  - Times: planned `ANKUNFTSZEIT` / `ABFAHRTSZEIT` (to the minute), actual or forecast `AN_PROGNOSE` /
    `AB_PROGNOSE` (to the second), each with a status (REAL, PROGNOSE, UNBEKANNT or empty).
  - Train: `PRODUKT_ID`, `VERKEHRSMITTEL_TEXT`, `LINIEN_TEXT`; flags `FAELLT_AUS_TF` (cancelled),
    `ZUSATZFAHRT_TF` (extra), `DURCHFAHRT_TF` (pass-through).
- One national day file: 431 MB, 1.67 million rows (2026-12-06, a Sunday).
- **Trains that do not stop are absent.** On 2026-12-06, Tannay has 162 rows, all regional trains (RL1 to RL4,
  TER), all with `DURCHFAHRT_TF = false`. An IC train goes from Nyon straight to Genève with no row at Coppet or
  Tannay. Nationwide, only 158 of 1.67 million rows are flagged as pass-throughs.

### Planned timetable (GTFS)

- Archive: https://archive.opentransportdata.swiss/timetable_gtfs_archive.htm. In `GTFS_FP2026_20260503.zip`,
  Tannay appears only on RL1 to RL4, R and 6 RE33 trips; non-stopping passages are not encoded. The Swiss GTFS
  profile states that all serviced stops must have a record
  (https://www.tp-info.ch/sites/default/files/2024-02/2023_gtfs_profil_switzerland.pdf).
- RE33 stops at Coppet, about 1.2 km from Tannay (GTFS coordinates): its Coppet times are a good proxy.
- IC and IR trains: pass times would have to be interpolated between Nyon and Genève (inference; accuracy untested).
- HRDF timetable format: whether it encodes pass-throughs is unverified
  (https://opentransportdata.swiss/en/cookbook/timetable-cookbook/hafas-rohdaten-format-hrdf/).

### Freight

- No per-train public data found (absence not proven).
- Monthly averages only, in "Züge pro Streckenabschnitt und Monat"
  (https://data.sbb.ch/explore/dataset/zugzahlen_pro_monat/): Mies-Tannay, September 2026, **433.5 trains per day**,
  of which 29.2 freight. Covers the last 12 months plus the same months a year earlier; latest month 2026-09.

### Licence and access

- Terms (https://opentransportdata.swiss/en/terms-of-use/): cite "opentransportdata.swiss" as source of the raw
  data; processing, analysis and publication allowed, including redistribution within an app, file or service;
  processed data published under your own name; no warranty.
- No registration or API key needed for the files (archive zips return HTTP 200, daily CSVs redirect to a signed
  URL).

### What it means here

- Precise times exist only for regional trains stopping at Tannay: about 160 of about 430 trains per day, so roughly
  a third. Fast trains, probably the loudest, and freight are missing.
- Training does not need train tags: frames without aircraft in the far radius are negatives anyway, and hard
  negative mining picks the confusing ones. The report cites the 433.5 trains per day figure.
- Interpolating the times of the fast trains is one of the [ideas not tried](#6-ideas-not-tried).
