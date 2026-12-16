#!/bin/bash
# The final scoring (src/acras_v2/final_test.py), with the code of the folder it is submitted from:
#   sbatch scripts/kuma/v2/final.sbatch freeze check        # validation days only
#   sbatch scripts/kuma/v2/final.sbatch detect              # then, once: sbatch scripts/kuma/v2/final.sbatch score
#SBATCH --job-name=acras-final
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/bolze/ml-acras/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/kuma/v2/env.sh
export PYTHONPATH=$PWD/src
cat COMMIT
for step in "$@"; do
  uv run --extra cnn --frozen --no-sync python -m acras_v2.cli final "$step"
done
