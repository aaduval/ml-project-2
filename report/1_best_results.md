# Best results

The best of each phase on one page, with the figure and the table behind each number. **v1** is the first approach (package `acras_v1`), **v2** the second one
(package `acras_v2`), which gives the final model. Everything that was tried on the way, good or bad, is in [`2_what_worked_what_failed.md`](2_what_worked_what_failed.md) and, one
line per question, in [`all_tests.csv`](../artifacts/all_tests.csv). The main numbers of this page as a file: [`best_results.csv`](../artifacts/best_results.csv).

## The final result

**The final model finds 86 to 93% of the propeller passages of 12 whole days that nothing was chosen on, at 1.6 to 26 false alarms per station-day.** Score: **0.889** (95% interval 0.812 to 0.939), against 0.910 on the 61
validation days.

The score is the mean share of the passages found at 1, 2, 5, 10 and 20 false alarms per station-day. A passage is a propeller aircraft within 5 km of a station and at least 5° above its horizon.
The model, its thresholds and its calibration were frozen before these days were read, and they were scored once (entry 54).
The table gives what a user gets with the frozen thresholds. The score itself is read on the detection curve of the test days, at exactly 1, 2, 5, 10 and 20, as on the validation days.

| False alarms per station-day aimed at | Obtained on the test days | Passages found | Turboprops | Pistons |
|---|---|---|---|---|
| 1 | 1.6 | **85.9%** (78 to 91) | 92% | 64% |
| 2 | 2.8 | 87.8% (81 to 93) | 92% | 71% |
| 5 | 6.8 | **90.8%** (84 to 96) | 93% | 84% |
| 10 | 13.3 | 92.3% (85 to 97) | 93% | 88% |
| 20 | 26.0 | 92.8% (85 to 97) | 94% | 89% |

![Detection curve on the test days](figures/v2_detection_curve_test_days.png)

Files: [`final_test.json`](../artifacts/tables/v2/test_days/final_test.json), [`final_model.json`](../artifacts/tables/v2/test_days/final_model.json) (frozen before), code
`src/acras_v2/final_test.py`.

## What the final model is

The average of four networks, then a mean over the last 30 s ([`final_model.py`](../src/acras_v2/final_model.py), weights in
[`artifacts/models/v2_final_model/`](../artifacts/models/v2_final_model/)):

- **two sequence networks** (`tcn_big64`, two seeds): they read the sound second by second and look back over about two minutes; 465,089 weights;
- **two window CNNs** (`cnn_recipe64_maps`, two seeds): they judge each second on the last 30 s; 154,817 weights.

Both read the spectrum in 152 bands that grow by 2% from 40 to 800 Hz, above the background of the last 10 minutes, and the direction of the sound without its absolute azimuth. They use the past only.

## From v1 to v2, on the same days

26 whole days, 598 passages, one alarm rule, the same seconds for every model (§10.3.4).

| Model | Score | Found at 1 false alarm per day |
|---|---|---|
| v1, CNN as delivered | 0.533 | 24% |
| same network, with the data, labels, preprocessing and training of v2 | 0.722 | 52% |
| v2, new CNN | 0.790 | 67% |
| v2, four networks at 1 Hz, 30 s mean | 0.858 | 77% |
| **v2, final model** | **0.891** | **83%** |

![From v1 to v2](figures/v1_to_v2_steps_same_days.png)

About half of the gain comes before any new network. The choices of v2 were made on days that include these 26, so its lines are a little optimistic.

## Best of v1

| What | Result | Where |
|---|---|---|
| **CNN as delivered, on 4 held-out days, read once** | **80.8%** of the 73 core passes (95% interval about 70 to 88%) at 0.60 false alarms per hour, about 14 per station-day | §4.13, [`v1/held_out_days/`](../artifacts/tables/v1/held_out_days/), [figure](figures/v1_detection_curve_held_out_days.png) |
| The same CNN in cross-validation | 84.8% on average over six trainings, at about 0.9 false alarms per hour (86.9% for the delivered one, the highest of the six) | §4.1, §4.5, [`v1/29_weeks/`](../artifacts/tables/v1/29_weeks/) |
| Baseline, boosted trees on 20 features | 50.7% on the held-out days at 0.51 false alarms per hour | §4.13 |

A core pass is within 5 km and at least **15°** above the horizon, and the result is read at one threshold. **Never put 80.8% next to 0.889 or 0.910:** they do not measure the same thing (§10.0).
Weights: [`v1_cnn/`](../artifacts/models/v1_cnn/) and [`v1_boosted_trees/`](../artifacts/models/v1_boosted_trees/).

## Best of v2, step by step

Validation score on 61 whole days, 1,422 passages: never compare a line with the table of the 26 days above. Only the lines that say so, and the final model, include the mean over the last 30 s.

| Step | Score | Where |
|---|---|---|
| Boosted trees (LightGBM) on 37 features | 0.722 | [`runs.csv`](../artifacts/tables/v2/runs.csv), entry 18 |
| First window CNN, mean of 3 seeds | 0.817 | [`seeds.csv`](../artifacts/tables/v2/seeds.csv), entry 18 |
| First sequence network kept, mean of 3 seeds | 0.829 | `seeds.csv`, entry 30 |
| Average of four networks at 1 Hz, 30 s mean | 0.877 | 31 |
| One sequence network with the new recipe, mean of 3 seeds | 0.883 | `seeds.csv`, entry 46 |
| **Final model** | **0.910** | 47 |

![Detection curves on the validation days](figures/v2_detection_curve_validation.png)

## Where the final model is strong, and where it is not

Validation days, mean over the five false alarm rates ([`recall_by_group.csv`](../artifacts/tables/v2/groups/recall_by_group.csv)).

| Strong | | Weak | |
|---|---|---|---|
| turboprops | 96% | pistons | 75% |
| closer than 3 km | 95 to 98% (under 1 km: 91%, only 53 passages) | 3 to 5 km | 80% |
| 10° or more above the horizon | 94 to 97% | 5 to 10° | 48% |
| passages of 60 s or more | 95% | under 30 s | 51% |

![Passages found in each group](figures/v2_recall_by_group.png)

## What to say with these numbers

- **The number to quote is 0.889**, with its interval and its 12 days. 0.910 is a validation score, after 98 settings scored on the same days.
- **The model rings more often than asked on new days:** 1.3 to 1.6 times the rate aimed at.
- **A part of the false alarms are probably aircraft** that the flight data does not know: an estimated 27 to 29% at 5 per station-day (entry 43).
- **The size of the loss from validation to test is not known well:** 12 days give a wide interval, which holds both values.
