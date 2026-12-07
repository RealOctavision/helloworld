#!/bin/sh
set -eu
D=experiments/2026-11-07_overnight_bridge/legacy_context53_only
V=research/2026-09-22_plan_support/.venv
DV=research/2026-09-22_plan_support/data/.venv
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/$V/lib/python3.12/site-packages/torch/lib"
export MPLCONFIGDIR=/private/tmp/capstone-matplotlib-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -f "$D/ppi_s502.json" ]; then
    "$V/bin/python" -u "$D/packet_teacher.py"
fi
PYTHONPATH=/private/tmp/quic53-s-reader "$DV/bin/python" -u "$D/context_join.py"
"$V/bin/python" -u "$D/assess.py"
