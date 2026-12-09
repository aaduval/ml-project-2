#!/bin/bash
#SBATCH --job-name=acras-r54-s1
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# R54 part 2 on Kuma: regenerate everything in R43's order with the three new weeks, then the final
# bundles and their calibration. Data and outputs stay in the private ~/acras (R50).
set -euo pipefail
cd ~/acras/repo
export ACRAS_DATA_DIR=$HOME/acras/data
LOG=$HOME/acras/logs
step() {
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name"
  local start=$(date +%s)
  "$HOME/acras/repo/.venv/bin/acras" "$@" > "$LOG/$name.log" 2>&1
  echo "$(date '+%H:%M:%S') done  $name in $(( $(date +%s) - start )) s"
}
step 01_calibrate calibrate
step 02_label label
step 03_noise_maps noise-maps
step 04_calibrate calibrate
step 05_label label
"$HOME/acras/repo/.venv/bin/python" ~/acras/snapshot.py ~/acras/logs/snapshot_after_s1 > "$LOG/s1_snapshot.log" 2>&1
echo "$(date '+%H:%M:%S') all done"
