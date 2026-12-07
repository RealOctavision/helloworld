#!/bin/zsh
# CPU phase for time-split windows: build packs, set up code_<w>/ (copied code), fit tree. Runs alongside GPU work.
D=${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
M=<project>/side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5
X=<project>/tmp/overnight_1127/XS.h5; T=<project>/tmp/past_future
for spec in ${=WINDOWS:-w0:202503,202504,202505 w9:202406,202407,202408 w6:202409,202410,202411 w3:202412,202501,202502}; do
  w=${spec%%:*}; months=${spec#*:}; K=$T/$w/packs; C=$D/code_$w
  if [[ ! -f $K/protocol.json ]]; then
    (cd $D && TRAIN_MONTHS=$months OMP_NUM_THREADS=1 $P -u build_past.py $M $X $K > $D/build_$w.log 2>&1) || { echo "$w build failed"; continue; }
  fi
  mkdir -p $C $T/$w/data
  cp $D/code/*.py $D/code/public_checkpoint.pth $K/protocol.json $K/groups.json $K/sub_train.npy $C/
  for s in calibration selection base_valid test; do ln -sfn $T/data/$s $T/$w/data/$s; done
  ln -sfn $T/$w/data $C/data
  echo "$w built"
  [[ -f $C/tree_past.ubj ]] || (cd $D && OMP_NUM_THREADS=8 $P -u train_tree.py $K $C > $D/tree_$w.log 2>&1); echo "$w tree exit $?"
done
echo PREP_DONE
