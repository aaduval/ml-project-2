#!/bin/bash
# Trains the CNN of the given run configs on the five folds, with the code of the folder it is submitted from (made by
# scripts/kuma/v2/push_code.sh):  sbatch scripts/kuma/v2/cnn.sbatch cnn
# Faster, one job per fold:  for k in 0 1 2 3 4; do sbatch scripts/kuma/v2/cnn.sbatch cnn --folds $k; done
# An input larger than 24 GB needs a whole GPU:  sbatch -p l40s scripts/kuma/v2/cnn.sbatch x
#SBATCH --job-name=acras-cnn
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G  # mig24gb allows at most 5,900 MB per CPU
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/bolze/ml-acras/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/kuma/v2/env.sh
export PYTHONPATH=$PWD/src  # this folder's code, whatever the environment was installed from
cat COMMIT
nvidia-smi -L
uv run --frozen --no-sync python -m acras_v2.cli cnn "$@"
