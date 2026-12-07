#!/bin/sh
set -eu
experiment=experiments/2026-11-07_overnight_bridge/temporal_labels/paid_labels
runtime=research/2026-09-22_plan_support/.venv/bin/python
data_runtime=research/2026-09-22_plan_support/data/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$data_runtime" -u "$experiment/candidates.py" > "$experiment/candidates.log" 2>&1
"$runtime" -u "$experiment/policy.py" > "$experiment/policy.log" 2>&1
"$data_runtime" -u "$experiment/reveal.py" > "$experiment/reveal.log" 2>&1
"$runtime" -u "$experiment/fit.py" > "$experiment/fit.log" 2>&1
"$runtime" -u "$experiment/evaluate.py" > "$experiment/evaluate.log" 2>&1
