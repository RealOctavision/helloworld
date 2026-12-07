#!/bin/sh
# From the project root, after linear.py completed. Every command writes only to this run.
set -eu
experiment=experiments/2026-11-07_overnight_bridge/temporal_labels
runtime=research/2026-09-22_plan_support/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$runtime" -u "$experiment/student.py" > "$experiment/student.log" 2>&1
"$runtime" -u "$experiment/evaluate.py" > "$experiment/evaluate.log" 2>&1
"$runtime" -u "$experiment/score.py" > "$experiment/score.log" 2>&1
