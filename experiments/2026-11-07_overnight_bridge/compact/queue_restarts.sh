#!/bin/sh
set -eu
E=experiments/2026-11-07_overnight_bridge/compact
PY=research/2026-09-22_plan_support/.venv/bin/python
while [ ! -f "$E/early_gate/services.csv" ]; do sleep 60; done
"$PY" -u "$E/restarts.py" fit > "$E/restarts.log" 2>&1
"$PY" -u "$E/restarts.py" confirm >> "$E/restarts.log" 2>&1
