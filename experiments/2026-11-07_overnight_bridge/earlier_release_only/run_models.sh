#!/bin/sh
set -eu
d=experiments/2026-11-07_overnight_bridge/earlier_release_only
py=research/2026-09-22_plan_support/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -u "$d/design.py"
for s in 301 302; do for m in expanded_KD champion; do "$py" -u "$d/infer.py" "$m" "$s"; done; done
for s in 501 502; do for m in fusion student447; do "$py" -u "$d/infer.py" "$m" "$s"; done; done
