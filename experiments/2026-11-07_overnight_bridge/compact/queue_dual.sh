#!/bin/sh
set -eu
E=experiments/2026-11-07_overnight_bridge/compact
PY=research/2026-09-22_plan_support/.venv/bin/python
while [ ! -f "$E/restarts/receipt.json" ] && [ ! -f "$E/restarts/no_training.json" ]; do sleep 60; done
"$PY" -u "$E/dual.py" train > "$E/dual.log" 2>&1
"$PY" -u "$E/dual.py" confirm >> "$E/dual.log" 2>&1
