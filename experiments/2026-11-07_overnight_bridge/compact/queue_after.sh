#!/bin/sh
# All compute-heavy jobs in this lane are sequential. Locks are checked before scoring.
set -eu
E=experiments/2026-11-07_overnight_bridge/compact
PY=research/2026-09-22_plan_support/.venv/bin/python
while [ ! -f "$E/training/rank139_s302_kd.json" ]; do sleep 30; done
"$PY" -u "$E/selection.py" base > "$E/select_base.log" 2>&1
"$PY" -u "$E/residual.py" > "$E/train_residual.log" 2>&1
"$PY" -u "$E/tiny.py" > "$E/train_tiny.log" 2>&1
"$PY" -u "$E/selection.py" final > "$E/select_final.log" 2>&1
"$PY" -u "$E/early_gate.py" lock > "$E/select_early.log" 2>&1
"$PY" -u "$E/benchmark.py" > "$E/benchmark.log" 2>&1
"$PY" -u "$E/evaluate.py" > "$E/confirm.log" 2>&1
"$PY" -u "$E/evaluate.py" --summarize >> "$E/confirm.log" 2>&1
"$PY" -u "$E/prefix_eval.py" > "$E/prefix.log" 2>&1
"$PY" -u "$E/early_gate.py" confirm > "$E/confirm_early.log" 2>&1
