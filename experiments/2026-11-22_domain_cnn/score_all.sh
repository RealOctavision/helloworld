#!/bin/zsh
# score the reranker caches (+ fresh11k) for the new runs: one process per model (model loaded once), two models at a time
cd ${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
sc(){ RUN_DIR=results/$1 GROUPS=1 GROUPS_FILE=$2 CTX=stats OUT=scores/$1 OMP_NUM_THREADS=1 $P score_v2.py fresh11k valid spare blind trainplus train test > scores/$1_all.log 2>&1; }
(sc g816 groups.json; sc g818 groups.json) &
(sc g817 groups.json; sc gf815 fine/groups.json) &
wait
echo SCORE_ALL_DONE
