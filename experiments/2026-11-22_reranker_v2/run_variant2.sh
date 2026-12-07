#!/bin/zsh
# usage: run_variant2.sh NAME ZCACHE FRESHZ ENRICH FEATS [MEMORY]
#   ZCACHE: folder with valid/spare/blind/trainplus/train/test score caches (z.npy + y/ix symlinks)
#   FRESHZ: folder with z.npy for cache/fresh11k rows from the same model
#   MEMORY=train retrains the pattern ranker on this model's spare scores (default: train it, as the original pipeline does)
set -e
N=$1; Z=${2:A}; FZ=${3:A}; HERE=${0:A:h}; D=$HERE/runs/$N; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
REF=$HERE/../2026-11-22_widehead_macro95/seeds/ens3/reference
mkdir -p $D/models $D/reference $D/cache
cp $HERE/train.py $HERE/reference.py $D/
for s in valid spare blind trainplus train test; do [ -e $D/cache/$s ] || ln -s $Z/$s $D/cache/$s; done
for f in counts.npy prior.npy; do [ -e $D/reference/$f ] || ln -s $(readlink -f $REF/$f) $D/reference/$f; done
cd $D
export FRESH_DIR=fresh11k FRESH_Z=$FZ ENRICH=$4 FEATS=$5
$P train.py train > train_experts.log 2>&1
$P reference.py train_memory > train_memory.log 2>&1
$P reference.py select > select.log 2>&1
$P reference.py evaluate_selected > evaluate.log 2>&1
echo "DONE $N"; tail -2 evaluate.log
