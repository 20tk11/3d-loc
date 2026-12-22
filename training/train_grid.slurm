#!/bin/bash
#SBATCH -A hpc_vision4uav
#SBATCH --gres=gpu:h200:1
#SBATCH --job-name=grid-training
#SBATCH --output=train_%j.log
#SBATCH --error=train_%j.err
#SBATCH --cpus-per-task=8

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
module load python312
source "${VENV_PATH:-$HOME/vision-loc/uav-localization}/bin/activate"

sampling="${1:-grid}"
batch_size="${2:-144}"

echo "Job $SLURM_JOB_ID on $(hostname) | sampling=$sampling | batch_size=$batch_size"
python -c 'import torch; print("PyTorch", torch.__version__); assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU", torch.cuda.get_device_name(0))'

python -u mainv2.py \
    --train-dir "$HOME/data/train" \
    --val-dir "$HOME/data/validation" \
    --batch-size "$batch_size" \
    --sampling "$sampling"