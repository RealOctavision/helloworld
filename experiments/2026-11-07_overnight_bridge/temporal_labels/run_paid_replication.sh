#!/bin/sh
set -eu
experiment=experiments/2026-11-07_overnight_bridge/temporal_labels/paid_labels
output="$experiment/five_seed_4k"
runtime=research/2026-09-22_plan_support/.venv/bin/python
data_runtime=research/2026-09-22_plan_support/data/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 CAPSTONE_PAID_REPLICATION=five_seed_4k
"$data_runtime" -u "$experiment/candidates.py" > "$output/candidates.log" 2>&1
"$runtime" -u "$experiment/policy.py" > "$output/policy.log" 2>&1
"$data_runtime" -u "$experiment/reveal.py" > "$output/reveal.log" 2>&1
"$runtime" -u "$experiment/fit.py" > "$output/fit.log" 2>&1
"$runtime" -u "$experiment/evaluate_five.py" > "$output/evaluate.log" 2>&1
"$runtime" -u "$experiment/brief_five.py" > "$output/verify.log" 2>&1
