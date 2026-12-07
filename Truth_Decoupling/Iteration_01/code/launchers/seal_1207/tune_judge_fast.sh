#!/bin/bash
# tune_judge_fast.sh -- Gemini 3.1 Pro, 2026-12-07 Beijing. Runs stage_c_side_judge.py run via stage_c/scripts/chain.sh
# with configurable --workers / --workers3 (default 16 / 8) without touching tune_judge.sh while lane B is running.
# usage (host, project dir): [WORKERS=16] [WORKERS3=8] bash <this> LANE CAP JOBFILE ...
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
LANE=${1:?lane}; CAP=${2:?cap}; shift 2
W1=${WORKERS:-16}
W3=${WORKERS3:-8}
L=Iteration_01/logs/seal_1207; mkdir -p "$L"
S=Iteration_01/results/sel_1203/stage_c
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') tune_judge_fast $LANE (w=$W1/$W3): $*" >> "$L/tune_judge.log"; }
rm -f "$L/TUNE_JUDGE_${LANE}_DONE" "$L/TUNE_JUDGE_${LANE}_FAILED"
for jf in "$@"; do
  n=$(basename "$jf" .json)
  say "start $n"
  bash "$S/scripts/chain.sh" "stagec_$n" "$jf" "$CAP" --workers "$W1" --workers3 "$W3" >> "$S/logs/tune_judge_$n.out" 2>&1
  rc=$?
  say "$n exit $rc"
  [ "$rc" -eq 0 ] || { touch "$L/TUNE_JUDGE_${LANE}_FAILED"; exit 1; }
done
touch "$L/TUNE_JUDGE_${LANE}_DONE"
