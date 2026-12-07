#!/bin/sh
set -eu
E=experiments/2026-11-07_overnight_bridge/compact
PY=research/2026-09-22_plan_support/.venv/bin/python
while [ ! -f "$E/deployment/crossed_receipt.json" ]; do sleep 30; done
"$PY" -u "$E/conditional_prefix.py" > "$E/conditional_prefix.log" 2>&1
"$PY" -u "$E/report.py"
"$PY" -u "$E/choices.py"
"$PY" -u "$E/final_audit.py" > "$E/final_audit.log" 2>&1
