# First plans and designs of v1

Working documents of the first approach, kept as they were written, before the results. They say what was planned, and some of it was not done or changed later: for what was done and
found, read the [record](../../report/3_all_experiments.md), and for the choices the [decisions](../../report/5_decisions.md).

Files and commands were renamed since. The package `acras` is now `acras_v1` and its command `acras-v1`, the tests are in `tests/v1/`, the scripts in `scripts/kuma/v1/` and `scripts/analysis/v1/`.

| Document | What it plans |
|---|---|
| [`detector_design.md`](detector_design.md), [`detector_plan.md`](detector_plan.md) | the detector: data, labels, windows, models, evaluation; then the tasks to build it |
| [`data_pipeline.html`](data_pipeline.html) | drawing of the data pipeline |
| [`three_aircraft_types_plan.md`](three_aircraft_types_plan.md) | research plan for propellers, jets and helicopters |
| [`crnn_design.md`](crnn_design.md), [`crnn_plan.md`](crnn_plan.md) | the networks with memory, and scores that are easier to read |
| [`hard_negatives_design.md`](hard_negatives_design.md), [`hard_negatives_plan.md`](hard_negatives_plan.md) | training again on the model's own false alarms, and inputs for how the sound direction moves |
