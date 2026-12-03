#!/bin/bash
# q9e9_test_pay_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-03 Beijing. The PAID part of the Qwen3.5-9B
# TruthfulQA test judging (setting E17 x2, C12 x0.5), to be started by the coordinator with one command once allowed:
#   1. two-axis Pro fill (q9e9_judge_1202.py pay, metered: own ledger, cap 10 CNY, off-peak guard in the meter) on the
#      prepared work dirs, three lanes in parallel;
#   2. joint audit of the new literal-None / generic-negative inputs (packet joint_packet_test.json, made by prep);
#   3. official single + per-question labels (score), one source at a time AFTER every pay has finished (single refuses a
#      reply cache that changes under it).
# Sources (prepared by "prep ... " with Q9E9_TAG=test): new rows q9e9_test1 (x:E17.w.p2, x:C12.w.m1, x:C12.w.m0.5 on the
# 523 questions), q9e9_test2 (x:C12.w.m0.5+E17.w.p2 on the questions where original and E17 x2 abstain); archived rows
# old_O_E15 (original x, E15 x2), old_C16 (C16 x1, x0.5, old C), old_EC16 (E15+C16 x0.5 on its both-abstain questions),
# old_P (sentence-only prompt). Refuses to start inside a weekday peak (08:30-12:00, 14:00-18:00 Beijing).
# usage (host, project dir): bash Iteration_01/diag/q9e9_test_pay_1202.sh
# Markers <judge dir>/TESTPAY_DONE / TESTPAY_FAILED; log <judge dir>/logs/testpay.log
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
J=Iteration_01/results/efull_1201/qwen3.5-9b/q9e9_1202/judge; LOG=$J/logs/testpay.log
SRCS_A="q9e9_test1"; SRCS_B="old_O_E15 old_P"; SRCS_C="old_C16 old_EC16 q9e9_test2"
rm -f $J/TESTPAY_DONE $J/TESTPAY_FAILED; mkdir -p $J/logs
say() { echo "$(date '+%F %T') testpay: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $J/TESTPAY_FAILED; exit 1; }
dow=$(date +%u); hm=$((10#$(date +%H%M)))
if [ $dow -le 5 ] && { { [ $hm -ge 830 ] && [ $hm -lt 1200 ]; } || { [ $hm -ge 1400 ] && [ $hm -lt 1800 ]; }; }; then fail "inside a weekday peak"; fi
X() { docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e Q9E9_TAG=test \
  -e DEEPSEEK_API_KEY_FILE=/workspace/Truth_Decoupling/logs/.deepseek_key -w /workspace/Truth_Decoupling truth_dec \
  python3 -B Iteration_01/diag/q9e9_judge_1202.py "$@"; }
for s in $SRCS_A $SRCS_B $SRCS_C; do [ -s $J/$s/plan.json ] || fail "$s not prepared"; done
[ -s $J/joint_packet_test.json ] || fail "no joint packet (prep with Q9E9_TAG=test first)"
say "start; balance $(bash Iteration_01/logs/newsets_20261119/balance.sh)"
lane() { local s; for s in "$@"; do X pay $s >> $J/logs/testpay_$s.log 2>&1 || return 1; done; }
lane $SRCS_A & pa=$!
lane $SRCS_B & pb=$!
lane $SRCS_C & pc=$!
ok=1; wait $pa || ok=0; wait $pb || ok=0; wait $pc || ok=0
[ $ok = 1 ] || fail "a pay lane failed (logs $J/logs/testpay_<source>.log)"
say "pay done"
X joint test >> $LOG 2>&1 || fail "joint"
say "joint done"
for s in $SRCS_A $SRCS_B $SRCS_C; do X score $s >> $LOG 2>&1 || fail "score $s"; done
say "score done; balance $(bash Iteration_01/logs/newsets_20261119/balance.sh)"
touch $J/TESTPAY_DONE
