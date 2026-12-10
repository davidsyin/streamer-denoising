#!/usr/bin/env bash
set -euo pipefail
PIC_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export JULIA_DEPOT_PATH="$PIC_ROOT/runtime/depot"
export JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_NUM_PRECOMPILE_TASKS=4
export PYTHON="$PIC_ROOT/../.venv/bin/python"
export MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=-1
export OPENBLAS_NUM_THREADS=1
"$PIC_ROOT/runtime/julia-1.9.4/bin/julia" --project="$PIC_ROOT/environment" -e \
  'using Pkg; Pkg.instantiate(); Pkg.build("PyCall"); Pkg.precompile()'
