#!/bin/sh
set -eu
d=experiments/2026-11-07_overnight_bridge
f=$d/five_compact
r=$f/recovery
py=research/2026-09-22_plan_support/.venv/bin/python
while test ! -f "$r/lock.json"; do sleep 20; done
for pop in S_May 202504 202505 S_April; do
  if test "$pop" = S_April; then while test ! -f "$d/review/final_family_lock.json"; do sleep 30; done; fi
  while test ! -f "$f/${pop}_verification.json"; do sleep 30; done
  if test ! -f "$r/${pop}_verification.json"; then "$py" -u "$r/assessment.py" "$pop"; fi
  "$py" -u "$r/report.py"
done
