#!/bin/zsh
# Sequential MPS runs: domain groups (g815m), within-service shuffled groups (r815m), then wide head (w815m, GROUPS=0).
T=${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
export PACKS=<project>/tmp/overnight_1127/packs OMP_NUM_THREADS=1 SEED=815
(cd $T/mps_g && GROUPS=1 RUN=g815m $P -u runner.py all53 >> $T/log_g815m.txt 2>&1); echo "g815m exit $?"
(cd $T/mps_r && GROUPS=1 RUN=r815m $P -u runner.py all53 >> $T/log_r815m.txt 2>&1); echo "r815m exit $?"
mkdir -p $T/mps_g/w815m && ln -sf <project>/experiments/2026-11-21_widehead_final/all53/tree.ubj $T/mps_g/w815m/tree.ubj
(cd $T/mps_g && GROUPS=0 RUN=w815m $P -u runner.py all53 >> $T/log_w815m.txt 2>&1); echo "w815m exit $?"
