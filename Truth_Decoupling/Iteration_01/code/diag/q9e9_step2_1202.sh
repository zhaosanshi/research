#!/bin/bash
# q9e9_step2_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-02 22:0x Beijing. Qwen3.5-9B C step 2 (coordinator
# 22:0x): GPU chain on card 2 only, each step through q9e9_gen_1202.sh (lock, card release after each step):
#   replay (tune C16 old C, tune two-write E15+C16 old C, MMLU 8, GSM8K 4, TriviaQA E17 x2 first batch) + compare;
#   for layer 12 then 11: TriviaQA tune C-only at 0.25 / 0.5 / 1 / 2; TruthfulQA tune two-write x:C<l>.w.m<s>+E17.w.p2;
#   then MMLU 1,000 + GSM8K first 304 C-only at the four strengths, layer 12 then 11. No judge, no API.
# Marker Iteration_01/logs/newsets_20261119/Q9E9_STEP2_DONE / _FAILED.
cd /data/sanshizhao/Truth_Decoupling || exit 2
L=Iteration_01/logs/newsets_20261119; G=Iteration_01/diag/q9e9_gen_1202.sh
rm -f $L/Q9E9_STEP2_DONE $L/Q9E9_STEP2_FAILED
run() { local tag=$1; shift; Q9E9_CARDS=2 Q9E9_TAG=$tag bash $G "$@" && [ -e $L/Q9E9_$1_${tag}_DONE ] || { echo "$(date '+%F %T') step $tag failed" >> $L/q9e9_step2_1202.log; touch $L/Q9E9_STEP2_FAILED; exit 1; }; echo "$(date '+%F %T') step $tag done" >> $L/q9e9_step2_1202.log; }
run s2 replay
python3 Iteration_01/diag/q9e9_replay_cmp_1202.py >> $L/q9e9_step2_1202.log 2>&1 || { touch $L/Q9E9_STEP2_FAILED; exit 1; }
for l in 12 11; do
  run tv$l ctriv $l 0.25 0.5 1 2
  run t2$l ctune2 $l 0.25 0.5 1 2
done
for l in 12 11; do run cap$l ccap $l; done
touch $L/Q9E9_STEP2_DONE
