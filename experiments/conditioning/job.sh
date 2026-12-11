#!/bin/bash
set -euo pipefail
phase="$1"
run="$2"
production="$3"
module purge
if [[ "$phase" == train || "$phase" == score ]]; then module load arch/h100; fi
module load pytorch-gpu/py3/2.6.0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/ct2-condition-mpl-${UID}-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
cd "$run/code"
exec bash "$production/runtime_python.sh" -u launch.py worker "$phase" "$run"
