#!/bin/zsh
# GPU: CNN logits on the XS evaluation sample; waits for any running CNN job. Then RQ4 fine-tunes (queue_ft.sh).
D=${0:A:h:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
O=<project>/tmp/drift/logits; X=<project>/tmp/drift/xs
export OMP_NUM_THREADS=1
while pgrep -f "predict.py cnn" > /dev/null; do sleep 15; done
job(){ [ -f $6 ] && return; GROUPS=$3 SEED=$4 $P $D/drift/predict.py cnn $D/$1 $2 $5 $6 2>&1 | grep -v Warning | grep -v "z = model"; }
for s in 815 816 817; do job code pw$s 0 $s $X $O/xs_pw$s.npy; job code pg$s 1 $s $X $O/xs_pg$s.npy; done
for w in w6 w9 w3 w0; do job code_$w pw815$w 0 815 $X $O/xs_pw815$w.npy; job code_$w pg815$w 1 815 $X $O/xs_pg815$w.npy; done
for s in 815 816 817; do job code pr$s 1 $s $X $O/xs_pr$s.npy; done
echo QUEUE_XS_DONE
