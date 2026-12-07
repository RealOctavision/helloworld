#!/bin/zsh
# Score caches and retrain the macro95 reranker for one recipe run.
# usage: run_seed.sh NAME RUN_DIR HEAD_HIDDEN   (RUN_DIR relative to 2026-11-21_widehead_final, e.g. results/w816)
set -e
R=$1; RD=$2; H=$3; HERE=${0:A:h}; D=$HERE/seeds/$R; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
mkdir -p $D/models $D/reference
cp $HERE/train.py $HERE/reference.py $HERE/summarize.py $D/
ln -sf $HERE/../2026-11-21_macro95/reference/counts.npy $D/reference/counts.npy
ln -sf $HERE/../2026-11-21_macro95/reference/prior.npy $D/reference/prior.npy
cd $D
for n in valid spare blind trainplus train test; do
  [ -f cache/$n/done ] && continue
  (RUN_DIR=$RD OUT=$D/cache HEAD_HIDDEN=$H OMP_NUM_THREADS=1 $P $HERE/score_wide.py $n > score_$n.log 2>&1 && touch cache/$n/done) &
done
wait
for n in valid spare blind trainplus train test; do [ -f cache/$n/done ] || { echo "SCORE FAIL $n"; exit 1; }; done
$P train.py train > train_experts.log 2>&1
$P reference.py train_memory > train_memory.log 2>&1
$P reference.py select > select.log 2>&1
$P reference.py evaluate_selected > evaluate.log 2>&1
$P summarize.py > summarize.log 2>&1
echo "DONE $R"
