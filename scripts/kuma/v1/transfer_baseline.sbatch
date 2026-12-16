#!/bin/bash
#SBATCH --job-name=acras-tr-baseline
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=12:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# R54 transfer runs for baseline: season and station, current threshold rule (record 4.3 is 26 weeks, coarse rule).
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
test -d results/research/x0_cnn || { echo "x0_cnn reference missing: run stage 2 first"; exit 3; }
step 30_transfer_baseline_summer_winter transfer --model baseline --train summer --test winter
step 31_transfer_baseline_winter_summer transfer --model baseline --train winter --test summer
step 32_transfer_baseline_s2_s1 transfer --model baseline --train-station ACRAS2-8 --test-station ACRAS1-8
step 33_transfer_baseline_s1_s2 transfer --model baseline --train-station ACRAS1-8 --test-station ACRAS2-8
echo "$(date '+%H:%M:%S') all done"
