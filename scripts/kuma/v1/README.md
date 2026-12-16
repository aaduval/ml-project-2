# Cluster jobs of v1

The jobs of the first approach on the EPFL cluster Kuma, **kept as they ran**. Those of stages 2 to 4, the seeds, the transfers and the curves start only on commit `40503be` of the code, and stop otherwise. At
that time the package was still called `acras` (now `acras_v1`) and these scripts were in `scripts/kuma/`: this is why the old name stays in them.

To run one of these steps with the code of today, use the command of [`docs/runbook.md`](../../../docs/runbook.md), or replace `acras.` by `acras_v1.` in the script and take out its check of the commit.

| Files | What they did |
|---|---|
| `part1_download.zsh`, `update_code.zsh` | on the laptop: download of the three added weeks (R54), then copy of the code to the cluster |
| `stage1.sbatch`, `stage1b.sbatch` | labels and calibration of the 29 weeks |
| `stage2.sbatch` | training windows, cross-validation, delivered models |
| `stage3.sbatch`, `stage3c.sbatch` | the four versions x22a to x22d |
| `stage4.sbatch` | final check of the best one on the test folds, then its model |
| `seeds.sbatch`, `transfer_*.sbatch`, `curves.sbatch` | other seeds, transfer between seasons and stations, detection curves |
| `snapshot.py`, `compare_s1.py`, `inaud_counts.py`, `month_breakdown.py`, `wait_*.zsh` | checks between the stages |
