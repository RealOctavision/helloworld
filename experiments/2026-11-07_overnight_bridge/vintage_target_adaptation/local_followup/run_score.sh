#!/bin/sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=experiments/2026-11-07_overnight_bridge/vintage_target_adaptation
while [ ! -s "$d/local_followup/controls_lock.json" ] || [ ! -s "$d/middle_followup/w47_predictions_lock.json" ]; do sleep 4; done
research/2026-09-22_plan_support/.venv/bin/python -u "$d/local_followup/score.py"
