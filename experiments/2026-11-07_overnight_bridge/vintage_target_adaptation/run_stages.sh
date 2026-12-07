#!/bin/sh
# Called from workspace root after both approved byte-range downloads are initiated.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=experiments/2026-11-07_overnight_bridge/vintage_target_adaptation
P=research/2026-09-22_plan_support/.venv/bin/python
DP=research/2026-09-22_plan_support/data/.venv/bin/python
run(){ date -u; "$@"; }
waitfile(){
  file=$1
  bytes=$2
  while [ "$(stat -f%z "$file")" != "$bytes" ]; do sleep 5; done
}
run "$P" "$D/verify_source.py" seal
waitfile "$D/W44.range" 400836950
run "$P" -u "$D/verify_source.py" purchase
run "$DP" -u "$D/prepare.py" select purchase
run "$DP" -u "$D/prepare.py" disclose purchase
run "$P" -u "$D/infer.py" purchase
run "$P" -u "$D/adapter.py"
waitfile "$D/W45.range" 400688743
run "$P" -u "$D/verify_source.py" test
run "$DP" -u "$D/prepare.py" select test
run "$P" -u "$D/infer.py" test
run "$DP" -u "$D/prepare.py" disclose test
run "$P" -u "$D/score_outputs.py"
date -u
