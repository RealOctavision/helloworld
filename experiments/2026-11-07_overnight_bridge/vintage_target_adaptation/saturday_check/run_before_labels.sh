#!/bin/sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
K=experiments/2026-11-07_overnight_bridge/vintage_target_adaptation/saturday_check
while [ "$(stat -f%z "$K/SAT.range")" != "320699190" ]; do sleep 3; done
research/2026-09-22_plan_support/.venv/bin/python -u "$K/prepare_sat.py" source
research/2026-09-22_plan_support/data/.venv/bin/python -u "$K/prepare_sat.py" select
