#!/bin/sh
set -eu
experiment=experiments/2026-11-07_overnight_bridge/temporal_labels/month_swap
runtime=research/2026-09-22_plan_support/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$runtime" -u "$experiment/fit.py" > "$experiment/fit.log" 2>&1
"$runtime" -u "$experiment/evaluate.py" > "$experiment/evaluate.log" 2>&1
"$runtime" -u "$experiment/brief_swap.py" > "$experiment/verify.log" 2>&1
