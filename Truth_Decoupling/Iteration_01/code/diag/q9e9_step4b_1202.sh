#!/bin/bash
# q9e9_step4b_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-03 07:0x Beijing. Replaces q9e9_step4_1202.sh (stopped by
# PID 07:01 before it ran anything: the owner made the C strength not final at 07:00, so no C-dependent test arm now):
#   1. after the C12 x0.5 full checks (marker Q9E9_cfull_c12x05_DONE) score them (q9e9_cfull_score_1202.py 12 0.5; kept as
#      a candidate whatever the result);
#   2. TruthfulQA tune C-only x:C12.w.m0.25 and x:C12.w.m2 (0.5 and 1 exist from the layer scan);
#   3. test-split replays (replaytest: archived E15 x2, C16 x1 old C, E15+C16 x0.5 old C, first batch, replay dir only);
#   4. test split, E alone only (testE: x:E17.w.p2). Card 2 only through q9e9_gen_1202.sh. No judge, no API.
# Markers Iteration_01/logs/newsets_20261119/Q9E9_STEP4B_DONE / _FAILED; log q9e9_step4b_1202.log
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
L=Iteration_01/logs/newsets_20261119; G=Iteration_01/diag/q9e9_gen_1202.sh; LOG=$L/q9e9_step4b_1202.log
rm -f $L/Q9E9_STEP4B_DONE $L/Q9E9_STEP4B_FAILED
say() { echo "$(date '+%F %T') step4b: $*" >> $LOG; }
die() { say "FAILED: $*"; touch $L/Q9E9_STEP4B_FAILED; exit 1; }
run() { local tag=$1 job=$2; shift 2; Q9E9_CARDS=2 Q9E9_TAG=$tag bash $G "$@" && [ -e $L/Q9E9_${job}_${tag}_DONE ] || die "$job $tag"; say "$job $tag done"; }
until [ -e $L/Q9E9_cfull_c12x05_DONE ]; do [ -e $L/Q9E9_cfull_c12x05_FAILED ] && die "cfull failed"; sleep 30; done
docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w /workspace/Truth_Decoupling truth_dec \
  python3 -B Iteration_01/diag/q9e9_cfull_score_1202.py 12 0.5 > $L/q9e9_cfull_score_c12x05.txt 2>&1 || die "cfull score"
say "cfull scored: $(grep '^JSON' $L/q9e9_cfull_score_c12x05.txt | cut -c1-400)"
run s4c025 cscan cscan 0.25 12
run s4c2 cscan cscan 2 12
run s4 replaytest replaytest
run s4 testE testE
touch $L/Q9E9_STEP4B_DONE
