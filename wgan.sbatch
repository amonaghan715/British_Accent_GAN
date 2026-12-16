#!/bin/bash
# British Accent GAN (english_dialects, all 11 configs). Submit from ~/british_accent_gan on moosehead.
# Extra args are passed to gan.py, e.g.: sbatch --time=00:30:00 gan.sbatch --epochs 1
#SBATCH --job-name=accent-gan
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$SLURM_SUBMIT_DIR/hf_cache"
echo "[$(date)] on $(hostname)"
python3 wgan.py --out-dir . "$@"
echo "[$(date)] done"
