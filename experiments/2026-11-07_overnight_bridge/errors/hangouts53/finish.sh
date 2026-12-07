#!/bin/sh
set -eu
h=experiments/2026-11-07_overnight_bridge/errors/hangouts53
runner=side_experiments/2026-11-06_specificity53/run_ml.sh
while test ! -f "$h/verification.json"; do sleep 10; done
sh "$runner" "$h/diagnose.py"
sh "$runner" "$h/verify_h53.py"
sh "$runner" "$h/report_h53.py"
