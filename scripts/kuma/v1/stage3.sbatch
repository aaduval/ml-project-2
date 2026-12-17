#!/bin/bash
#SBATCH --job-name=acras-x22
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=36:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# Stage 3: the four arms registered in R55/R55a, all 5 folds, then each one's val-day screen against
# x0_cnn (stage0 --pair: readouts, paired stats, stations, airport_path, fa_kinds, W-screen verdict).
# Test numbers stay sealed (arms are not x0_). Cheapest arms first, so partial results come early.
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
for arm in x22a_cnn_mo x22d_cnn_nd x22b_cnn_hn_jet x22c_cnn_hn_all; do
  pystep 17_research_$arm -m acras_v1.research.run --exp $arm --folds 0,1,2,3,4
  pystep 18_screen_$arm -m acras_v1.research.stage0 --pair --runs x0_cnn,$arm --split val
done
echo "$(date '+%H:%M:%S') all done"
