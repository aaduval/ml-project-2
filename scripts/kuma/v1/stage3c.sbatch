#!/bin/bash
#SBATCH --job-name=acras-x22c4
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=03:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# Stage 3c: finish x22c_cnn_hn_all after the quota failure of job 5245390.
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
"$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.__version__); sys.exit(0 if ok else 4)"
test -d results/research/x0_cnn || { echo "x0_cnn reference missing: run stage 2 first"; exit 3; }
# Rerun of x22c's fold 4 only (job 5245390 hit the home quota while saving it; run_experiment keeps
# the rows of folds 0-3 already in results/research/x22c_cnn_hn_all.csv), then x22c's screen.
pystep 17_research_x22c_cnn_hn_all_fold4 -m acras_v1.research.run --exp x22c_cnn_hn_all --folds 4
pystep 18_screen_x22c_cnn_hn_all -m acras_v1.research.stage0 --pair --runs x0_cnn,x22c_cnn_hn_all --split val
echo "$(date '+%H:%M:%S') all done"
