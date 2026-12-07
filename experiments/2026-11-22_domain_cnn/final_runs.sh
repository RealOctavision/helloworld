#!/bin/zsh
# Build candidate ensembles (mean z) and train reranker v2 on each; the final choice is made on valid.
cd ${0:A:h}; P=<project>/research/2026-09-22_plan_support/.venv/bin/python; S=scores
$P ens_v2.py $S/ens_g3 $S/g815 $S/g816 $S/g817 > $S/ens_g3.log 2>&1
$P ens_v2.py $S/ens_g4 $S/g815 $S/g816 $S/g817 $S/g818 > $S/ens_g4.log 2>&1
$P ens_v2.py $S/ens_g6 $S/g815 $S/g816 $S/g817 $S/g818 $S/gf815 $S/gb815 > $S/ens_g6.log 2>&1
$P ens_v2.py $S/ens_g4w3 $S/g815 $S/g816 $S/g817 $S/g818 $S/full_w815 $S/full_w816 $S/full_w817 > $S/ens_g4w3.log 2>&1
$P ens_v2.py $S/ens_g6w3 $S/g815 $S/g816 $S/g817 $S/g818 $S/gf815 $S/gb815 $S/full_w815 $S/full_w816 $S/full_w817 > $S/ens_g6w3.log 2>&1
echo ENS_BUILT
cd ../2026-11-22_reranker_v2
for e in g3 g4 g4w3; do ./run_variant2.sh rv2_ens$e ../2026-11-22_domain_cnn/scores/ens_$e ../2026-11-22_domain_cnn/scores/ens_$e/fresh11k 1 1 > runs_rv2_ens$e.log 2>&1 & done; wait
for e in g6 g6w3; do ./run_variant2.sh rv2_ens$e ../2026-11-22_domain_cnn/scores/ens_$e ../2026-11-22_domain_cnn/scores/ens_$e/fresh11k 1 1 > runs_rv2_ens$e.log 2>&1 & done; wait
echo FINAL_RUNS_DONE
