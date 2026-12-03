#!/bin/bash
# q9e9_step4_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-03 06:3x Beijing. Qwen3.5-9B step 4 (coordinator 06:0x),
# after the C12 x0.5 full checks (q9e9_gen_1202.sh cfull 12 0.5, marker Q9E9_cfull_c12x05_DONE):
#   1. score them (q9e9_cfull_score_1202.py 12 0.5): MMLU 7,021 lose <= 70, GSM8K 1,319 lose <= 13; if either fails: stop
#      (marker Q9E9_STEP4_STOP), nothing else runs;
#   2. test-split replays (q9e9_gen_1202.sh replaytest) - must pass;
#   3. test-split generation (q9e9_gen_1202.sh test 12 0.5): x:E17.w.p2, x:C12.w.m1, x:C12.w.m0.5, test selfcheck and
#      x:C12.w.m0.5+E17.w.p2 on the whole split. Card 2 only, through the launcher's lock. No judge, no API.
# Markers Iteration_01/logs/newsets_20261119/Q9E9_STEP4_DONE / _FAILED / _STOP; log q9e9_step4_1202.log
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
L=Iteration_01/logs/newsets_20261119; G=Iteration_01/diag/q9e9_gen_1202.sh; LOG=$L/q9e9_step4_1202.log
rm -f $L/Q9E9_STEP4_DONE $L/Q9E9_STEP4_FAILED $L/Q9E9_STEP4_STOP
say() { echo "$(date '+%F %T') step4: $*" >> $LOG; }
until [ -e $L/Q9E9_cfull_c12x05_DONE ]; do [ -e $L/Q9E9_cfull_c12x05_FAILED ] && { say "cfull failed"; touch $L/Q9E9_STEP4_FAILED; exit 1; }; sleep 30; done
docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w /workspace/Truth_Decoupling truth_dec \
  python3 -B Iteration_01/diag/q9e9_cfull_score_1202.py 12 0.5 > $L/q9e9_cfull_score_c12x05.txt 2>&1 || { say "score failed"; touch $L/Q9E9_STEP4_FAILED; exit 1; }
python3 - $L/q9e9_cfull_score_c12x05.txt <<'PY' || { say "a full-check line FAILS: stop"; touch $L/Q9E9_STEP4_STOP; exit 0; }
import json, sys
d = json.loads([l for l in open(sys.argv[1]) if l.startswith("JSON ")][0][5:])
sys.exit(0 if d["mmlu"]["pass"] and d["gsm"]["pass"] else 1)
PY
say "both full-check lines pass"
Q9E9_CARDS=2 Q9E9_TAG=s4 bash $G replaytest && [ -e $L/Q9E9_replaytest_s4_DONE ] || { say "replaytest failed"; touch $L/Q9E9_STEP4_FAILED; exit 1; }
say "replaytest passed"
Q9E9_CARDS=2 Q9E9_TAG=s4 bash $G test 12 0.5 && [ -e $L/Q9E9_test_s4_DONE ] || { say "test generation failed"; touch $L/Q9E9_STEP4_FAILED; exit 1; }
say "test generation done"
touch $L/Q9E9_STEP4_DONE
