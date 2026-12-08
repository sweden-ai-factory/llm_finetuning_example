#!/bin/bash -l
#SBATCH -J qwen15b_lora_dolly_arrhenius
#SBATCH -A naiss2026-3-657-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out

module load GPU/Python/3.13.5-bare-gcc-2025b-eb
source .venv-arrhenius/bin/activate   # venv must be built on a GPU node (ARM), see README

export HF_HOME=${HF_HOME:-${SCRATCH:-$PWD}/.cache/huggingface}
export HF_DATASETS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME

export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false

python tools/prep_dolly.py --max_train_samples 10000 --max_val_samples 1000

accelerate launch   --multi_gpu   --num_processes ${SLURM_GPUS:-4}   --num_machines 1   src/train.py   --bf16   --output_dir outputs/qwen15b_lora_dolly_arrhenius   --per_device_batch_size 2   --epochs 1   --num_workers 8   "$@"