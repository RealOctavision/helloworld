#!/bin/zsh
# usage: run_variant.sh NAME ENRICH FEATS  -> runs/NAME (experts retrained; pattern ranker reused from ens3; select on valid; blind/test)
set -e
N=$1; HERE=${0:A:h}; D=$HERE/runs/$N; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
ENS=$HERE/../2026-11-22_widehead_macro95/seeds/ens3
mkdir -p $D/models $D/reference $D/cache
cp $HERE/train.py $HERE/reference.py $D/
for s in valid spare blind trainplus train test; do [ -e $D/cache/$s ] || ln -s $ENS/cache/$s $D/cache/$s; done
for f in counts.npy prior.npy; do [ -e $D/reference/$f ] || ln -s $(readlink -f $ENS/reference/$f) $D/reference/$f; done
cp $ENS/reference/ranker.txt $D/reference/ranker.txt
cd $D
FRESH_DIR=${4:-fresh} ENRICH=$2 FEATS=$3 $P train.py train > train_experts.log 2>&1
FRESH_DIR=${4:-fresh} ENRICH=$2 FEATS=$3 $P reference.py select > select.log 2>&1
FRESH_DIR=${4:-fresh} ENRICH=$2 FEATS=$3 $P reference.py evaluate_selected > evaluate.log 2>&1
echo "DONE $N"; tail -2 evaluate.log
