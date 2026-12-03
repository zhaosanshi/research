#!/bin/bash
# q9e9_step2b_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-02 23:5x Beijing. Qwen3.5-9B C step 2, variant layer
# (coordinator 23:5x: the middle layer L15 next to the rule's L12): GPU chain on card 2 only through q9e9_gen_1202.sh
# for ONE C layer: TriviaQA tune C-only (0.25 / 0.5 / 1 / 2), TruthfulQA tune two-write x:C<l>.w.m<s>+E17.w.p2, then
# MMLU 1,000 + GSM8K first 304 C-only at the four strengths. The replays of q9e9_step2_1202.sh (22:03, all identical)
# are not repeated (same programs, same day, same container image). No judge, no API.
# usage: bash Iteration_01/diag/q9e9_step2b_1202.sh LAYER     Marker Q9E9_STEP2B_<LAYER>_DONE / _FAILED
cd /data/sanshizhao/Truth_Decoupling || exit 2
L=Iteration_01/logs/newsets_20261119; G=Iteration_01/diag/q9e9_gen_1202.sh; C=${1:?layer}
rm -f $L/Q9E9_STEP2B_${C}_DONE $L/Q9E9_STEP2B_${C}_FAILED
run() { local tag=$1; shift; Q9E9_CARDS=2 Q9E9_TAG=$tag bash $G "$@" && [ -e $L/Q9E9_$1_${tag}_DONE ] || { echo "$(date '+%F %T') step $tag failed" >> $L/q9e9_step2b_1202.log; touch $L/Q9E9_STEP2B_${C}_FAILED; exit 1; }; echo "$(date '+%F %T') step $tag done" >> $L/q9e9_step2b_1202.log; }
run tv$C ctriv $C 0.25 0.5 1 2
run t2$C ctune2 $C 0.25 0.5 1 2
run cap$C ccap $C
touch $L/Q9E9_STEP2B_${C}_DONE
