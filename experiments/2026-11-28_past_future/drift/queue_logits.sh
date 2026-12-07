#!/bin/zsh
# GPU: CNN logits of saved runs on the 360-day sample (months) and on the test split; CPU trees run separately.
D=${0:A:h:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
O=<project>/tmp/drift/logits; M=<project>/tmp/drift/months; T=<project>/tmp/past_future/data/test
export OMP_NUM_THREADS=1
job(){ # code run groups seed data out
  [ -f $6 ] && return; GROUPS=$3 SEED=$4 $P $D/drift/predict.py cnn $D/$1 $2 $5 $6 2>&1 | grep -v Warning | grep -v "z = model"; }
for s in 815 816 817; do job code pw$s 0 $s $M $O/months_pw$s.npy; job code pg$s 1 $s $M $O/months_pg$s.npy; done
for w in w0 w3 w6 w9; do job code_$w pw815$w 0 815 $M $O/months_pw815$w.npy; job code_$w pg815$w 1 815 $M $O/months_pg815$w.npy; done
for s in 816 817; do job code pw$s 0 $s $T $O/test_pw$s.npy; done
for s in 815 816 817; do job code pg$s 1 $s $T $O/test_pg$s.npy; done
echo QUEUE_LOGITS_DONE
