#!/bin/sh
set -eu
E=experiments/2026-11-07_overnight_bridge/errors
P=research/2026-09-22_plan_support/.venv/bin/python
while test ! -f "$E/bounded/test_receipt.json" || test ! -f "$E/test_receipt.json"; do sleep 12; done
"$P" "$E/synthesis.py"
"$P" "$E/rank_diagnostic.py"
"$P" "$E/verify_results.py"
"$P" "$E/write_report.py"
