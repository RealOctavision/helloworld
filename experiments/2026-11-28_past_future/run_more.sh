#!/bin/zsh
# Confirmation runs under time shift: random sub-label control (pr815), then seed 816 for domain / wide / random.
# All arms share the same past-only tree (code/tree_past.ubj).
D=${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
export PACKS=<project>/tmp/past_future/packs OMP_NUM_THREADS=1
for spec in ${=SPECS:-pr815:1:815:sub_train_random.npy pg816:1:816:sub_train.npy pw816:0:816:sub_train.npy pr816:1:816:sub_train_random.npy}; do
  run=${spec%%:*}; rest=${spec#*:}; g=${rest%%:*}; rest=${rest#*:}; s=${rest%%:*}; f=${rest#*:}
  mkdir -p $D/code/$run; ln -sf $D/code/tree_past.ubj $D/code/$run/tree.ubj
  (cd $D/code && GROUPS=$g SEED=$s SUBFILE=$f RUN=$run $P -u runner.py all53 >> $D/log_$run.txt 2>&1); echo "$run exit $?"
done
echo ALL_DONE
