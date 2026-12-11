#!/bin/bash
set -euo pipefail
phase="$1"
pilot="$2"
source_code="$3"
source_run="$4"
module purge
if [[ "$phase" == prepare ]]; then module load arch/h100; fi
module load pytorch-gpu/py3/2.6.0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/ct2-pilot-mpl-${UID}-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
runtime=(bash "$source_code/runtime_python.sh" -u)
cd "$pilot/code"
case "$phase" in
  prepare)
    "${runtime[@]}" prepare.py --run-dir "$pilot" --production "$source_code" --source-run "$source_run" --checkpoint "$pilot/checkpoint/current.ckpt"
    ;;
  fit)
    arms=(frozen shared host contrastive)
    "${runtime[@]}" fit.py --run-dir "$pilot" --arm "${arms[${SLURM_ARRAY_TASK_ID:?}]}"
    ;;
  report)
    "${runtime[@]}" report.py --run-dir "$pilot"
    ;;
  *) exit 2 ;;
esac
