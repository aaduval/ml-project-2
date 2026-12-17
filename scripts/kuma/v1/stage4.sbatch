#!/bin/bash
#SBATCH --job-name=acras-wfinal
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00
#SBATCH --output=/home/aaduval/acras/logs/%x-%j.out
# Stage 4 (R55, R56), queued afterok on stage 3: pick the registered arm from the val screens by the
# min rule (largest min of the recall_core and causal changes among W-screen passers), read it once
# on the 5 CV test folds (stage0 --pair --split test --unseal), then train its final bundle into
# models/final_cnn{suffix}. No promotion here: W-final's six conditions are read from the tables
# afterwards, and select-final --promote runs only if the arm wins. x22e is not run (R56).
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
"$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.__version__); sys.exit(0 if ok else 4)"
BEST=$("$PY" - <<'PYEOF'
import sys
from pathlib import Path
import pandas as pd
best, best_v = None, None
for arm in ("x22a_cnn_mo", "x22b_cnn_hn_jet", "x22c_cnn_hn_all", "x22d_cnn_nd"):
    f = Path(f"results/research/stage0/pair_paired_x0_cnn_{arm}_val.csv")
    if not f.exists():
        print(f"{arm}: no val screen table", file=sys.stderr); sys.exit(5)
    d = pd.read_csv(f).set_index("metric")
    ok = bool(d.loc["recall_core", "w_screen"])
    v = min(d.loc["recall_core", "delta"], d.loc["recall_causal", "delta"])
    print(f"{arm}: w_screen {ok}, min rule {v:+.4f}", file=sys.stderr)
    if ok and (best_v is None or v > best_v):
        best, best_v = arm, v
print(best or "")
PYEOF
)
echo "$(date '+%H:%M:%S') registered arm (R56 min rule): ${BEST:-none}"
test -n "$BEST" || { echo "no arm passed the W-screen: the R54 CNN stays (R55)"; exit 0; }
pystep 19_wfinal_$BEST -m acras_v1.research.stage0 --pair --runs x0_cnn,$BEST --split test --unseal
step 20_train_final_$BEST train-final --model cnn --exp $BEST
echo "$(date '+%H:%M:%S') all done"
