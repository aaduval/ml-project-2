#!/bin/bash
#SBATCH --job-name=acras-common
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# Common rule shared with the other team (research/common_rule.py): x0_hgb and x0_cnn, val and test.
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
test "$(git rev-parse --short HEAD)" = "0d2ae6a" || { echo "repo is not at 0d2ae6a"; exit 3; }
test -d results/research/x0_cnn || { echo "x0_cnn reference missing: run stage 2 first"; exit 3; }
RUNS=x0_hgb,x0_cnn
pystep 40_common_val -m acras.research.common_rule --runs $RUNS --split val
pystep 41_common_test -m acras.research.common_rule --runs $RUNS --split test --unseal
echo "$(date '+%H:%M:%S') all done"
