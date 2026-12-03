#!/bin/bash
# q9e9_judge_lane_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-03 00:2x Beijing. One judging lane of C step 3:
# for each given layer (after its TriviaQA generation marker Q9E9_ctriv_s3tv<l>_DONE): export_ord q9e9o_C<l> (four
# strengths), prep, pay (metered, own ledger, off-peak guard inside the meter), joint (tag o<l>), score; all through
# q9e9_judge_1202.py in the container. Markers <judge dir>/S3_C<l>_DONE / _FAILED; log <judge dir>/logs/s3_C<l>.log.
# usage (host, project dir): bash Iteration_01/diag/q9e9_judge_lane_1202.sh LAYER...
cd /data/sanshizhao/Truth_Decoupling || exit 2
L=Iteration_01/logs/newsets_20261119; J=Iteration_01/results/efull_1201/qwen3.5-9b/q9e9_1202/judge
X() { docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e Q9E9_TAG=$TAG \
  -e DEEPSEEK_API_KEY_FILE=/workspace/Truth_Decoupling/logs/.deepseek_key -w /workspace/Truth_Decoupling truth_dec \
  python3 -B Iteration_01/diag/q9e9_judge_1202.py "$@"; }
for c in "$@"; do
  TAG=o$c; lg=$J/logs/s3_C$c.log; rm -f $J/S3_C${c}_DONE $J/S3_C${c}_FAILED
  until [ -e $L/Q9E9_ctriv_s3tv${c}_DONE ]; do [ -e $L/Q9E9_STEP3_FAILED ] && { touch $J/S3_C${c}_FAILED; exit 1; }; sleep 30; done
  { [ -e $J/inputs/q9e9o_C$c.json ] || X export_ord q9e9o_C$c Iteration_01/newsets/efull_1201/triviaqa_q9e9c/qwen3.5-9b/tune \
        x:C$c.w.m0.25 x:C$c.w.m0.5 x:C$c.w.m1 x:C$c.w.m2; } >> $lg 2>&1 \
    && X prep q9e9o_C$c >> $lg 2>&1 && X pay q9e9o_C$c >> $lg 2>&1 && X joint o$c >> $lg 2>&1 && X score q9e9o_C$c >> $lg 2>&1 \
    && touch $J/S3_C${c}_DONE || { touch $J/S3_C${c}_FAILED; }
done
