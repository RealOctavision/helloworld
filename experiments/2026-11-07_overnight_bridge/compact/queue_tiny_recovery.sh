#!/bin/sh
set -eu
E=experiments/2026-11-07_overnight_bridge/compact
PY=research/2026-09-22_plan_support/.venv/bin/python
while [ ! -f "$E/dual/receipt.json" ] && [ ! -f "$E/dual/skipped.json" ] && [ ! -f "$E/dual/partial_budget.json" ]; do sleep 60; done
"$PY" -u "$E/tiny_recovery.py" train > "$E/tiny_recovery.log" 2>&1
"$PY" -u "$E/tiny_recovery.py" confirm >> "$E/tiny_recovery.log" 2>&1
