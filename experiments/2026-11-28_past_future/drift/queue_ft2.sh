#!/bin/zsh
# GPU: more RQ4 fine-tunes (seed 817, random-sublabel control, k=300) after queue_ft.sh.
D=${0:A:h:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
export OMP_NUM_THREADS=1
until grep -q QUEUE_FT_DONE $D/drift/queue_ft.log; do sleep 20; done
ft(){ n=ft_$1_$4_k$5; [ -f $D/code/$n/test.json ] && return
  GROUPS=$2 SEED=$3 POOL=$4 $P $D/drift/finetune.py $D/code $1 $5 $n 2>&1 | grep -E "FT_RESULT|Error|Traceback|error" ; }
ft pw817 0 817 post 1000; ft pg817 1 817 post 1000
ft pr815 1 815 post 1000; ft pr816 1 816 post 1000; ft pr817 1 817 post 1000
ft pw817 0 817 post 10000; ft pg817 1 817 post 10000
ft pw815 0 815 post 300; ft pg815 1 815 post 300; ft pw816 0 816 post 300; ft pg816 1 816 post 300; ft pw817 0 817 post 300; ft pg817 1 817 post 300
ft pr815 1 815 post 10000; ft pr816 1 816 post 10000
echo QUEUE_FT2_DONE
