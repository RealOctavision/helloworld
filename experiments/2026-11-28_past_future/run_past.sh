#!/bin/zsh
# Past-only runs: wide head (pw815) then domain (pg815). Tree fitted separately by train_tree.py (started first).
D=${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python; K=<project>/tmp/past_future/packs
cp $K/protocol.json $K/groups.json $K/sub_train.npy $D/code/
mkdir -p $D/code/pw815 $D/code/pg815
ln -sf $D/code/tree_past.ubj $D/code/pw815/tree.ubj; ln -sf $D/code/tree_past.ubj $D/code/pg815/tree.ubj
(cd $D && OMP_NUM_THREADS=8 $P -u train_tree.py $K > tree.log 2>&1 &)
export PACKS=$K OMP_NUM_THREADS=1 SEED=815 TREE_WAIT=1
(cd $D/code && GROUPS=0 RUN=pw815 $P -u runner.py all53 >> $D/log_pw815.txt 2>&1); echo "pw815 exit $?"
(cd $D/code && GROUPS=1 RUN=pg815 $P -u runner.py all53 >> $D/log_pg815.txt 2>&1); echo "pg815 exit $?"
