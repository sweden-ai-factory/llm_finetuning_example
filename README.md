# LLM Finetune (Dolly 15k)

This package fine-tunes **Qwen/Qwen2.5-1.5B-Instruct** using **LoRA** on a subset of **databricks-dolly-15k** (CC BY-SA 3.0). It includes SLURM scripts for Leonardo, LUMI, MeluXina and Arrhenius. Use `tools/prep_dolly.py` to download and convert Dolly to JSONL. This is meant to be an example on how to run LLM finetuning jobs on different EuroHPC clusters.

## Quick start

On LUMI and Leonardo, the modules contain all the needed packages and are called accordingly from the submission script. In particular, on LUMI the relevant software can be accessed with

```bash
module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
```
On LUMI, the most straightforward way to run things is using their container (see the slurm script for more details).

On Leonardo:

```bash
ml profile/deeplrn cineca-ai
```

On Leonardo, models and datasets need to be prefetched from the login node.
Running `python tools/prep_dolly.py` will download the dataset to the right folder. To download the model, HF cli can be used: `hf download Qwen/Qwen2.5-1.5B-Instruct`. 
LUMI has internet access so the model can be downloaded on the fly, but the script still expects training and validation datasets to be prefetched for compatibility with Leonardo.

The training can then be run with:

```bash
sbatch run_leonardo.slurm # same thing for run_lumi.slurm, run_meluxina.slurm and run_arrhenius.slurm
```

On Meluxina, a venv has to be created after importing the `PyTorch` module. This can only be done on a compute node (the module system is only installed on compute nodes). In the venv, install the same versions as on Arrhenius (below), without the torch line, since torch comes from the module.

On Arrhenius, all the packages are in one Apptainer image, built from `container/finetuning.def`. A ready-made copy of the image on Arrhenius is planned; until then, build it once. The GPU nodes are ARM, so the image is built on a GPU node.
Clone the repo on project storage, not in `$HOME`, and from the repo folder:

```bash
export APPTAINER_CACHEDIR=$PWD/.cache/apptainer
sbatch -A <project>-gpu -p gpu --gpus=1 -c 16 --mem=128G -t 01:00:00 \
       -o build_%j.out --wrap "apptainer build --fakeroot finetuning.sif container/finetuning.def"
```

It takes a few minutes; `build_<jobid>.out` ends with `Build complete`. `run_arrhenius.slurm` uses `finetuning.sif` in the repo folder; for an image elsewhere, submit with `IMG=/path/to/image.sif sbatch run_arrhenius.slurm`.

Or use a venv instead, created **on a GPU node** (the login node is x86):

```bash
srun -A <project>-gpu -p gpu --gpus=1 -c 8 --mem=32G -t 00:20:00 --pty bash -l
module load GPU/Python/3.13.5-bare-gcc-2025b-eb
python3 -m venv .venv-arrhenius && source .venv-arrhenius/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.27.0 peft==0.22.0 accelerate==1.16.0 datasets==5.2.0 tokenizers==0.23.3
```

and submit with `VENV=.venv-arrhenius sbatch run_arrhenius.slurm`.

Compute nodes have internet access, so `run_arrhenius.slurm` runs `tools/prep_dolly.py` and downloads the model inside the job. Put your project's GPU account in `#SBATCH -A` and submit from the repo folder:

```bash
mkdir -p logs
sbatch run_arrhenius.slurm
sbatch run_arrhenius.slurm --max_train_samples 300 --max_eval_samples 50   # short test run
```

On GH200 GPUs (Arrhenius, JUPITER), training with torch 2.11 can end with `eval_loss=nan` because of PyTorch's cuDNN attention kernel; `src/train.py` turns it off. Do the same in your own scripts.

Expected result on Arrhenius (4 x GH200, 10,000 training examples, 1 epoch):
`eval_loss=1.45` (perplexity 4.25), about 9 minutes.

*## Tracking runs with MLflow (optional)

With `--mlflow`, `src/train.py` records each run with [MLflow](https://mlflow.org):
the settings, the training loss and learning rate every 50 steps, `eval_loss` and perplexity after every epoch, and at the end the training time, GPU-hours and peak GPU memory. The runs are saved in `mlflow.db` in the repo folder.MLflow is in the container image; with a venv, install it first (pip install mlflow==3.18.1, on a GPU node)

On Arrhenius, `run_arrhenius.slurm --mlflow` also starts the MLflow viewer while the job runs, and the log prints the `ssh` command to connect to it from your computer:

```bash
sbatch run_arrhenius.slurm --mlflow
grep -A2 "MLflow viewer" logs/qwen15b_lora_dolly_arrhenius_<jobid>.out
```

Run the printed `ssh` command on your computer, then open the printed address. The viewer stops when the job ends. To compare runs afterwards, copy `mlflow.db` to your computer and run `mlflow ui --backend-store-uri sqlite:///mlflow.db` there (same MLflow version). The viewer has no login: while it runs on the cluster, other users could open it if they know the node and port.

## JupyterLab on a GPU node (optional)

To work in notebooks with the same packages and a GPU, start JupyterLab as a job,
from the repo folder:

```bash
sbatch tools/jupyter.slurm
grep -A3 "JupyterLab:" logs/jupyter_<jobid>.out
```

Run the printed `ssh` command on your computer, then open the printed address; it
contains the login token. The session runs for at most 1 hour (`#SBATCH -t`) and uses
GPU hours the whole time, so stop it when you are done: `scancel <jobid>`.
The token is written to the job log, which other members of your project can read.
JupyterLab is in the container image; with a venv, install it first
(`pip install jupyterlab==4.6.7`, on a GPU node) and submit with
`VENV=.venv-arrhenius sbatch tools/jupyter.slurm`.

## Licensing
- Dataset: databricks-dolly-15k (CC BY-SA 3.0) — commercial use allowed with attribution and share-alike. See dataset card. 
- Code: Apache‑style MIT/Apache compatible packages.
