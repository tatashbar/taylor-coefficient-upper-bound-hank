#!/bin/sh
# Runs the half-plane test for every model of Tables 1 and 2 at several truncations.
# Three streams run in parallel; each writes one output file per run into ../outputs.
cd "$(dirname "$0")"
O=../outputs
run() { tag=$1; shift; echo "### $(date +%H:%M:%S) $*" > $O/halfplane_$tag.txt; env "$@" >> $O/halfplane_$tag.txt 2>&1; echo "### exit $? $(date +%H:%M:%S)" >> $O/halfplane_$tag.txt; }
(
run rank_05_T1600 T=1600 L=750 python halfplane_models.py rank 0.5
run rank_05_T2400 T=2400 L=1150 python halfplane_models.py rank 0.5
run one_05_T600 T=600 L=250 python halfplane_models.py one 0.5
run one_01_T600 T=600 L=250 python halfplane_models.py one 0.1
run one_05_T1600 T=1600 L=750 python halfplane_models.py one 0.5
run one_01_T1600 T=1600 L=750 python halfplane_models.py one 0.1
run one_05_T2400 T=2400 L=1150 python halfplane_models.py one 0.5
run one_05_T3200 T=3200 L=1550 python halfplane_models.py one 0.5
run one_01_T3200 T=3200 L=1550 python halfplane_models.py one 0.1
touch $O/STREAM1_DONE
) &
(
run two_T600 T=600 L=250 python halfplane_models.py two 0.1 0.1
run two_T1600 T=1600 L=750 python halfplane_models.py two 0.1 0.1
run two_T2400 T=2400 L=1150 python halfplane_models.py two 0.1 0.1
run cf_base_T1600 T=1600 L=750 python halfplane_models.py cf base
run cf_base_T2400 T=2400 L=1150 python halfplane_models.py cf base
touch $O/STREAM2_DONE
) &
(
run cf_float_T1600 T=1600 L=750 python halfplane_models.py cf float
run cf_notax_T1600 T=1600 L=750 python halfplane_models.py cf notax
run cf_both_T1600 T=1600 L=750 python halfplane_models.py cf both
run cf_float_T2400 T=2400 L=1150 python halfplane_models.py cf float
run cf_notax_T2400 T=2400 L=1150 python halfplane_models.py cf notax
run cf_both_T2400 T=2400 L=1150 python halfplane_models.py cf both
touch $O/STREAM3_DONE
) &
wait
