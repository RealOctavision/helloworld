#!/bin/sh
# Run sequentially after first 2-block training process returns a complete receipt.
set -eu
E=experiments/2026-11-07_overnight_bridge/compact
PY=research/2026-09-22_plan_support/.venv/bin/python
while [ ! -f "$E/training/prefix2_s302_kd.json" ]; do sleep 30; done
for family in rank227 rank139; do
  "$PY" -u "$E/train.py" "$family" > "$E/train_$family.log" 2>&1
done
