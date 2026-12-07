#!/bin/zsh
# usage: run_mem.sh NAME FROM_RUN  -> runs/NAME: experts copied from runs/FROM_RUN, pattern ranker retrained with MEMFEATS=1 on spare
set -e
N=$1; F=$2; HERE=${0:A:h}; D=$HERE/runs/$N; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
mkdir -p $D/reference; cp $HERE/train.py $HERE/reference.py $D/; cp -R $HERE/runs/$F/models $D/models; cp -P $HERE/runs/$F/cache $D/ 2>/dev/null || cp -RP $HERE/runs/$F/cache $D/
for f in counts.npy prior.npy; do [ -e $D/reference/$f ] || ln -s $(readlink -f $HERE/runs/$F/reference/$f) $D/reference/$f; done
cd $D
FRESH_DIR=fresh11k ENRICH=1 FEATS=1 MEMFEATS=1 $P reference.py train_memory > train_memory.log 2>&1
FRESH_DIR=fresh11k ENRICH=1 FEATS=1 MEMFEATS=1 $P reference.py select > select.log 2>&1
FRESH_DIR=fresh11k ENRICH=1 FEATS=1 MEMFEATS=1 $P reference.py evaluate_selected > evaluate.log 2>&1
echo "DONE $N"; tail -2 evaluate.log
