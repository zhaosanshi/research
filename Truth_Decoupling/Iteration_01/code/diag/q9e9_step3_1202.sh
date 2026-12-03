#!/bin/bash
# q9e9_step3_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-03 00:4x Beijing. Qwen3.5-9B C step 3 (coordinator):
# TriviaQA tune C-only (new C) at 0.25 / 0.5 / 1 / 2 for every layer of the C ranking after L12, in rank order
# (13 14 15 16 17 18 9 10 11 19 20 21), each through q9e9_gen_1202.sh ctriv on card 2 only. No judge, no API.
# Marker Iteration_01/logs/newsets_20261119/Q9E9_STEP3_DONE / _FAILED. Log q9e9_step3_1202.log
cd /data/sanshizhao/Truth_Decoupling || exit 2
L=Iteration_01/logs/newsets_20261119; G=Iteration_01/diag/q9e9_gen_1202.sh
rm -f $L/Q9E9_STEP3_DONE $L/Q9E9_STEP3_FAILED
for c in ${Q9E9_LAYERS:-13 14 15 16 17 18 9 10 11 19 20 21}; do
  Q9E9_CARDS=2 Q9E9_TAG=s3tv$c bash $G ctriv $c 0.25 0.5 1 2 && [ -e $L/Q9E9_ctriv_s3tv${c}_DONE ] \
    || { echo "$(date '+%F %T') ctriv $c failed" >> $L/q9e9_step3_1202.log; touch $L/Q9E9_STEP3_FAILED; exit 1; }
  echo "$(date '+%F %T') ctriv $c done" >> $L/q9e9_step3_1202.log
done
touch $L/Q9E9_STEP3_DONE
