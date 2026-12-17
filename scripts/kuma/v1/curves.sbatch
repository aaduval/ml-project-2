#!/bin/bash
#SBATCH --job-name=acras-curves
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# R58: detection-rate vs false-alarms-per-day curves of every R54 run, val days and test folds.
set -euo pipefail
cd ~/acras/repo
export ACRAS_DATA_DIR=$HOME/acras/data
LOG=$HOME/acras/logs
PY="$HOME/acras/repo/.venv/bin/python"
pystep() {
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name"
  local start=$(date +%s)
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "$(date '+%H:%M:%S') done  $name in $(( $(date +%s) - start )) s"
}
test "$(git rev-parse --short HEAD)" = "40503be" || { echo "repo is not at 40503be"; exit 3; }
test -d results/research/x0_cnn || { echo "x0_cnn reference missing: run stage 2 first"; exit 3; }
RUNS=x0_hgb,x0_cnn,x22a_cnn_mo,x22b_cnn_hn_jet,x22c_cnn_hn_all,x22d_cnn_nd
pystep 21_curves_val -m acras_v1.research.curves --runs $RUNS --split val --out results/research/curves_r54
pystep 22_curves_test -m acras_v1.research.curves --runs $RUNS --split test --unseal --out results/research/curves_r54
echo "$(date '+%H:%M:%S') all done"
