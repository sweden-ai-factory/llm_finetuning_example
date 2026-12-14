#!/bin/bash -l
#SBATCH -J qwen15b_lora_dolly_arrhenius
#SBATCH -A <insert_allocation>   # the GPU allocation, e.g. naissXXXX-X-XXX-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out

# Two ways to get the packages (see README):
#   default:   the container image finetuning.sif, built in the repo folder from container/finetuning.def
#   venv: VENV=.venv-arrhenius sbatch run_arrhenius.slurm
if [[ -n "${VENV}" ]]; then
    # the venv must be built on a GPU node (ARM), see README
    module load GPU/Python/3.13.5-bare-gcc-2025b-eb
    source ${VENV}/bin/activate
    RUN=""
else
    # /nobackup (project storage) is not visible inside the container unless it is bound
    IMG=${IMG:-$PWD/finetuning.sif}
    BINDS=/nobackup
    [[ -n "${SCRATCH}" ]] && BINDS="${BINDS},${SCRATCH}"
    RUN="apptainer exec --nv --bind ${BINDS} ${IMG}"
fi

export HF_HOME=${HF_HOME:-${SCRATCH:-$PWD}/.cache/huggingface}
export HF_DATASETS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME

export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false

${RUN} python tools/prep_dolly.py --max_train_samples 10000 --max_val_samples 1000

# Optional: with --mlflow, also start the MLflow viewer on this node while the job runs,
# so you can follow the training live through an SSH tunnel
if [[ " $* " == *" --mlflow "* ]]; then
    MLFLOW_PORT=$((5000 + SLURM_JOB_ID % 1000))
    ${RUN} mlflow ui --backend-store-uri ${MLFLOW_TRACKING_URI:-sqlite:///mlflow.db} \
        --host 0.0.0.0 --port ${MLFLOW_PORT} > logs/mlflow_ui_${SLURM_JOB_ID}.log 2>&1 &
    MLFLOW_PID=$!
    echo "MLflow viewer: on your computer run"
    echo "  ssh -N -L localhost:38888:$(hostname):${MLFLOW_PORT} ${USER}@login.hpc.arrhenius.naiss.se"
    echo "and open http://localhost:38888 in your browser (if 38888 is busy on your computer, use another number)"
fi

${RUN} accelerate launch   --multi_gpu   --num_processes ${SLURM_GPUS:-4}   --num_machines 1   src/train.py   --bf16   --output_dir outputs/qwen15b_lora_dolly_arrhenius   --per_device_batch_size 2   --epochs 1   --num_workers 8   "$@"
STATUS=$?                                        
[[ -n "${MLFLOW_PID}" ]] && kill ${MLFLOW_PID}   # stop the viewer, so the job ends
exit ${STATUS}