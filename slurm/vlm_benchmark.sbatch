#!/bin/bash
#SBATCH --job-name=vlm_benchmark
#SBATCH --account=PAS3560
#SBATCH --partition=quad
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Benchmark the VLMs in scripts/vlm_models.json on one Ascend A100 80 GB (quad).
# Default task: shirt color of person crops, from the set made by shirt_labels.py.
# Run from the repo root on an Ascend login node. Extra words go to vlm_benchmark.py:
#   mkdir -p logs
#   sbatch slurm/vlm_benchmark.sbatch --limit 20 --models Qwen/Qwen3-VL-2B-Instruct
#   sbatch slurm/vlm_benchmark.sbatch
#   sbatch --gpus-per-node=2 slurm/vlm_benchmark.sbatch     # for InternVL3.5-38B
# VLM_DATASET=workspace/project/version runs a Roboflow dataset as is instead
# (needs ROBOFLOW_API_KEY in ~/.bv_llm_host/secrets.env).
# Resubmit the same command to continue after walltime.

set -eo pipefail
REPO_ROOT="${REPO_ROOT:-$SLURM_SUBMIT_DIR}"
overrides="$(export -p)"
set -a; source "$REPO_ROOT/config.env"; set +a
eval "$overrides"   # submit-time env beats config.env
source "$REPO_ROOT/slurm/common.sh"
load_secrets
if [[ -n "$VLM_DATASET" ]]; then
  name="${VLM_DATASET//\//__}"
  task=(--dataset "$VLM_DATASET")
else
  SHIRT_DIR="${SHIRT_DIR:-/fs/scratch/$OSC_ACCOUNT/$USER/shirt_colors}"
  [[ -d "$SHIRT_DIR/dataset" ]] || { echo "no $SHIRT_DIR/dataset; run shirt_labels.py make, label, build" >&2; exit 1; }
  name="$(basename "$SHIRT_DIR")"   # so each label set keeps its own results
  task=(--dataset-dir "$SHIRT_DIR/dataset" --limit 0 --min-side 448 --question
    "What color is the top (shirt or jacket) of the person in the middle of this drone image crop? Count teal and turquoise as blue. Answer unclear if the color cannot be determined.")
fi

# vlm_test.py uses the module's vllm and Python packages; nothing to install.
module load "vllm/${VLLM_VERSION:-0.23.0}"
nvidia-smi --query-gpu=name,memory.total --format=csv

# exec: Slurm's SIGTERM reaches Python, which stops the model server.
exec python -u "$REPO_ROOT/scripts/vlm_benchmark.py" \
  --out "${VLM_OUT:-$REPO_ROOT/results/vlm/$name}" "${task[@]}" "$@"
