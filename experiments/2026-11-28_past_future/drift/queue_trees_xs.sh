#!/bin/zsh
D=${0:A:h:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python
O=<project>/tmp/drift/logits; X=<project>/tmp/drift/xs
for c in code code_w6 code_w9 code_w3 code_w0; do [ -f $O/xs_${c}_tree.npy ] || NT=5 $P $D/drift/predict.py tree $D/$c $X $O/xs_${c}_tree.npy; done
echo QUEUE_TREES_XS_DONE
