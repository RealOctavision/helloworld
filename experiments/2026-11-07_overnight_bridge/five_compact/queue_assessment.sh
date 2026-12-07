#!/bin/sh
set -eu
base=experiments/2026-11-07_overnight_bridge
f=$base/five_compact
python=research/2026-09-22_plan_support/.venv/bin/python
while test ! -f "$f/weights_lock.json"; do sleep 30; done
for pop in S_May 202504 202505; do
  if test ! -f "$f/${pop}_verification.json"; then "$python" -u "$f/assess_compact.py" "$pop"; fi
done
if test ! -f "$f/benchmark_environment.json"; then "$python" -u "$f/benchmark.py"; fi
while test ! -f "$base/review/final_family_lock.json"; do sleep 30; done
if test ! -f "$f/S_April_verification.json"; then "$python" -u "$f/assess_compact.py" S_April; fi
"$python" -u "$f/report_compact.py"
