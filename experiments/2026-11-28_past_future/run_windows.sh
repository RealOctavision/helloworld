#!/bin/zsh
# GPU phase for time-split windows (PROTOCOL_windows.md): wide + domain arms, seed 815, after the seed-817 queue.
D=${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python; T=<project>/tmp/past_future
: # wait handled by run_queue2.sh
for w in ${=WINS:-w0 w9 w6 w3}; do
  C=$D/code_$w
  while [[ ! -f $C/protocol.json ]]; do sleep 60; done
  export PACKS=$T/$w/packs OMP_NUM_THREADS=1 SEED=815 TREE_WAIT=1
  for arm in pw:0 pg:1; do
    run=${arm%%:*}815$w; mkdir -p $C/$run; ln -sf $C/tree_past.ubj $C/$run/tree.ubj
    (cd $C && GROUPS=${arm#*:} RUN=$run $P -u runner.py all53 >> $D/log_$run.txt 2>&1); echo "$run exit $?"
  done
done
echo WINDOWS_DONE
