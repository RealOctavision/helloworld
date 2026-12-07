#!/bin/zsh
T=${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
export PACKS=<project>/tmp/overnight_1127/packs OMP_NUM_THREADS=1 SEED=816
(cd $T/mps_r && GROUPS=1 RUN=r816m $P -u runner.py all53 >> $T/log_r816m.txt 2>&1); echo "r816m exit $?"
(cd $T/mps_g && GROUPS=1 RUN=g816m $P -u runner.py all53 >> $T/log_g816m.txt 2>&1); echo "g816m exit $?"
