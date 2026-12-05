#!/usr/bin/env bash
# Run from repository root using the existing .venv. No installs/version checks.
set -euo pipefail

mobile_smoke_stamp=$(date -u +%Y%m%dT%H%M%SZ)_$$
mkdir -p outputs/logs
for mobile_smoke_threads in 16 64; do
  mobile_smoke_name="mobilenet_one_epoch_cuda_cpu${mobile_smoke_threads}_${mobile_smoke_stamp}"
  printf 'Starting one CUDA epoch with %s CPU threads\n' "$mobile_smoke_threads"
  env OMP_NUM_THREADS="$mobile_smoke_threads" \
      MKL_NUM_THREADS="$mobile_smoke_threads" \
      OPENBLAS_NUM_THREADS="$mobile_smoke_threads" \
    .venv/bin/python -u scripts/run_mobilenet_one_epoch.py \
      --cpu-threads "$mobile_smoke_threads" \
      --output "$PWD/outputs/runs/$mobile_smoke_name" "$@" \
    2>&1 | tee "outputs/logs/${mobile_smoke_name}.log"
done
