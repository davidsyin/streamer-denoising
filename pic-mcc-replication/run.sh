#!/usr/bin/env bash
set -euo pipefail
PIC_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export JULIA_DEPOT_PATH="$PIC_ROOT/runtime/depot"
export PYTHON="$PIC_ROOT/../.venv/bin/python"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PIC_ROOT/runtime/matplotlib"
export XDG_CACHE_HOME="$PIC_ROOT/runtime/cache"
export CUDA_VISIBLE_DEVICES=-1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export TF_NUM_INTRAOP_THREADS=4
export TF_NUM_INTEROP_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2
exec "$PIC_ROOT/runtime/julia-1.9.4/bin/julia" -t "${PIC_THREADS:-8}" \
  --project="$PIC_ROOT/environment" "$PIC_ROOT/run.jl" "$@"
