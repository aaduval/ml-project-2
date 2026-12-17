# Trained models

Everything needed to load the models is in this folder. Install the project first ([How to start](../../README.md#how-to-start)); no API key is needed to load a model.

| Folder | What it is | Size | Input |
|---|---|---|---|
| [`v2_final_model/`](v2_final_model/) | **the final model, the one to use**: four runs averaged, five networks each (`fold0.pt` to `fold4.pt`), with their settings (`.toml`, `cnn_meta_*.json`). 0.889 on the 12 test days | 25 MB | prepared inputs of a day (below) |
| [`v1_cnn/`](v1_cnn/) | CNN of the first approach, with its threshold, calibration and noise maps | 0.3 MB | SONIC records as the ACRAS API gives them |
| [`v1_boosted_trees/`](v1_boosted_trees/) | baseline of the first approach | 0.4 MB | the same |

## Final model (v2)

```python
from acras_v2.final_model import FinalModel

model = FinalModel.load()                                     # this folder; device="cuda" for a GPU
found = model.detections([("ACRAS1-8", "2025-11-21")])        # station, t, probability for each second
```

or `uv run acras-v2 detect ACRAS1-8/2025-11-21 --out detections.parquet`.

- It reads the prepared inputs of the day (packs and the `log` and `dir` blocks), made from the API data by the steps of [part 2 of the runbook](../../docs/runbook.md#part-2-second-approach-acras-v2). It has
  no function yet that takes raw records or the live stream.
- It uses the past only. `detections` gives the probability before calibration. The thresholds of each fold for 1, 2, 5, 10 and 20 false alarms per station-day and the calibration (Platt) are in
  [`final_model.json`](../tables/v2/test_days/final_model.json).

## CNN of the first approach (v1)

```python
from pathlib import Path
from acras_v1.detector import predict

p = predict(sonic_records, "ACRAS2-8", model_dir=Path("artifacts/models/v1_cnn"))   # calibrated probability per second
```

`sonic_records` is a reply of the API. Give at least 60 s of earlier sound (600 s recommended).

More on both: [Delivered models](../../report/6_results_guide.md#10-delivered-models).
