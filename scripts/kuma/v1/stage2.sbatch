#!/bin/bash
#SBATCH --job-name=acras-r54-s2
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=24:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# Stage 2 of the R54 rebuild on Kuma (code 40503be): training windows, the reference cross-validation
# (HGB, CNN), the R54 final bundles and their calibration, the reference research runs x0_cnn and
# x0_hgb (needed by the x22 screen) and the per-month breakdown. All flags default (off): this is
# the R54 reference the x22 arms are compared with. Data and outputs stay in the private ~/acras (R50).
set -euo pipefail
cd ~/acras/repo
export ACRAS_DATA_DIR=$HOME/acras/data
LOG=$HOME/acras/logs
PY="$HOME/acras/repo/.venv/bin/python"
step() {
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name"
  local start=$(date +%s)
  "$HOME/acras/repo/.venv/bin/acras" "$@" > "$LOG/$name.log" 2>&1
  echo "$(date '+%H:%M:%S') done  $name in $(( $(date +%s) - start )) s"
}
pystep() {
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name"
  local start=$(date +%s)
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "$(date '+%H:%M:%S') done  $name in $(( $(date +%s) - start )) s"
}
test "$(git rev-parse --short HEAD)" = "40503be" || { echo "repo is not at 40503be"; exit 3; }
test -z "$(git status --porcelain --untracked-files=no)" || { echo "repo has local changes"; exit 3; }
nvidia-smi --query-gpu=name --format=csv,noheader
"$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.__version__); sys.exit(0 if ok else 4)"
step 06_build_dataset build-dataset
pystep 06b_snapshot ~/acras/snapshot.py ~/acras/logs/snapshot_after_s2   # windows per class/group/week: first checkpoint (~1 h in)
step 07_cv_baseline cv --model baseline
step 08_cv_cnn cv --model cnn
step 09_train_final_baseline train-final --model baseline
step 10_train_final_cnn train-final --model cnn
step 11_select_final select-final
step 12_cal_final calibrate-bundle --model-dir models/final
step 13_cal_final_cnn calibrate-bundle --model-dir models/final_cnn
step 14_cal_final_baseline calibrate-bundle --model-dir models/final_baseline
for exp in x0_cnn x0_hgb; do
  pystep 15_research_$exp -m acras_v1.research.run --exp $exp --folds 0,1,2,3,4
done
pystep 16_month_breakdown ~/acras/month_breakdown.py
echo "$(date '+%H:%M:%S') all done"
