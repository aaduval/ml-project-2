#!/bin/bash
# Checks that the environment (installed from the login node: uv sync --frozen) sees the GPU. Submit it from the folder
# made by push_code.sh:  sbatch scripts/kuma/v2/setup.sbatch
#SBATCH --job-name=acras-setup
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/bolze/ml-acras/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/kuma/v2/env.sh
uv run --frozen --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
curl -sS -o /dev/null -w "internet from the compute node: %{http_code}\n" --max-time 10 https://pypi.org/simple/ || echo "no internet from the compute node"
