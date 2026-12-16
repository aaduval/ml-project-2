#!/bin/bash
#SBATCH --job-name=acras-r54-s1b
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=12:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# Resume of stage 1 (job 5234486, 6 h limit) from its first step not marked done; the delay fit
# runs about 3 h per pass over ACRAS2-8's 35,953 passes, so 04/05 would not fit in 6 h.
set -euo pipefail
cd ~/acras/repo
export ACRAS_DATA_DIR=$HOME/acras/data
LOG=$HOME/acras/logs
PREV=$LOG/acras-r54-s1-5234486.out
step() {
  local name=$1; shift
  if grep -q "done  $name " "$PREV" "$LOG"/acras-r54-s1b-*.out 2>/dev/null; then
    echo "$(date '+%H:%M:%S') skip  $name (done before)"; return
  fi
  echo "$(date '+%H:%M:%S') start $name"
  local start=$(date +%s)
  "$HOME/acras/repo/.venv/bin/acras" "$@" > "$LOG/$name.log" 2>&1
  echo "$(date '+%H:%M:%S') done  $name in $(( $(date +%s) - start )) s"
}
grep -q "all done" "$PREV" && { echo "stage 1 finished in 5234486; nothing to do"; exit 0; }
step 01_calibrate calibrate
step 02_label label
step 03_noise_maps noise-maps
step 04_calibrate calibrate
step 05_label label
"$HOME/acras/repo/.venv/bin/python" ~/acras/snapshot.py ~/acras/logs/snapshot_after_s1 > "$LOG/s1_snapshot.log" 2>&1
echo "$(date '+%H:%M:%S') all done"
