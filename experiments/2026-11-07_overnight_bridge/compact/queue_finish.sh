#!/bin/sh
set -eu
E=experiments/2026-11-07_overnight_bridge/compact
PY=research/2026-09-22_plan_support/.venv/bin/python
while [ ! -f "$E/tiny_recovery/receipt.json" ] && [ ! -f "$E/tiny_recovery/skipped.json" ]; do sleep 60; done
"$PY" -u "$E/cost_recheck.py" > "$E/cost_recheck.log" 2>&1
"$PY" -u "$E/report.py"
