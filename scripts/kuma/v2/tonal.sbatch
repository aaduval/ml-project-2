#!/bin/bash
# Makes the tonal inputs (lines, comb, log) from the 1 Hz files already on Kuma:  sbatch scripts/kuma/v2/tonal.sbatch lines comb log
#SBATCH --job-name=acras-tonal
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/bolze/ml-acras/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/kuma/v2/env.sh
export PYTHONPATH=$PWD/src
uv run --frozen --no-sync python -m acras_v2.cli tonal "$@"
