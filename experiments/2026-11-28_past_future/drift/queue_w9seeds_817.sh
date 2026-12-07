#!/bin/zsh
# GPU: w9 window (Jun-Aug 2024) seed 817, wide + domain, after the fine-tune queues; then XS logits for the decomposition.
D=${0:A:h:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python; T=<project>/tmp/past_future
until grep -q QUEUE_W9_DONE $D/drift/queue_w9seeds.log; do sleep 30; done
C=$D/code_w9; export PACKS=$T/w9/packs OMP_NUM_THREADS=1 SEED=817 TREE_WAIT=1
for arm in pw:0 pg:1; do
  run=${arm%%:*}817w9; mkdir -p $C/$run; ln -sf $C/tree_past.ubj $C/$run/tree.ubj
  (cd $C && GROUPS=${arm#*:} RUN=$run $P -u runner.py all53 >> $D/log_$run.txt 2>&1); echo "$run exit $?"
  GROUPS=${arm#*:} $P $D/drift/predict.py cnn $C $run <project>/tmp/drift/xs <project>/tmp/drift/logits/xs_$run.npy 2>&1 | grep DONE
done
echo QUEUE_W9B_DONE
