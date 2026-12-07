#!/bin/zsh
# GPU: RQ4 fine-tunes after the XS logits queue.
D=${0:A:h:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
export OMP_NUM_THREADS=1
until grep -q QUEUE_XS_DONE $D/drift/queue_xs.log; do sleep 20; done
ft(){ # run groups seed pool k
  n=ft_$1_$4_k$5; [ -f $D/code/$n/test.json ] && return
  GROUPS=$2 SEED=$3 POOL=$4 $P $D/drift/finetune.py $D/code $1 $5 $n 2>&1 | grep -E "FT|Error|Traceback|error" ; }
ft pw815 0 815 post 1000; ft pg815 1 815 post 1000
ft pw815 0 815 post 10000; ft pg815 1 815 post 10000
ft pw815 0 815 pre 10000; ft pg815 1 815 pre 10000
ft pw816 0 816 post 10000; ft pg816 1 816 post 10000
ft pw816 0 816 post 1000; ft pg816 1 816 post 1000
ft pw815 0 815 all 50000; ft pg815 1 815 all 50000
echo QUEUE_FT_DONE
