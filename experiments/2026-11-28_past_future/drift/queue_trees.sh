#!/bin/zsh
D=${0:A:h:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
O=<project>/tmp/drift/logits; M=<project>/tmp/drift/months
for c in code code_w0 code_w3 code_w6 code_w9; do [ -f $O/months_${c}_tree.npy ] || NT=6 $P $D/drift/predict.py tree $D/$c $M $O/months_${c}_tree.npy; done
echo QUEUE_TREES_DONE
