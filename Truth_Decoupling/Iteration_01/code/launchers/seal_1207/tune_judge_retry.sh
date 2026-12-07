#!/bin/bash
# tune_judge_retry.sh -- Gemini 3.1 Pro, 2026-12-07 Beijing. Runs stage_c_side_judge.py run via stage_c/scripts/chain.sh
# with configurable --workers / --workers3 (default 48 / 16). Retries transient network/empty-reply exit 1 up to 3 times
# (cached replies are preserved across runs); hard-fails immediately on contract/validation refusals (exit >= 2).
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
LANE=${1:?lane}; CAP=${2:?cap}; shift 2
W1=${WORKERS:-48}
W3=${WORKERS3:-16}
MAX_TRIES=${MAX_TRIES:-3}
L=Iteration_01/logs/seal_1207; mkdir -p "$L"
S=Iteration_01/results/sel_1203/stage_c
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') tune_judge_retry $LANE (w=$W1/$W3): $*" >> "$L/tune_judge.log"; }
rm -f "$L/TUNE_JUDGE_${LANE}_DONE" "$L/TUNE_JUDGE_${LANE}_FAILED"
for jf in "$@"; do
  n=$(basename "$jf" .json)
  rc=1
  for try in $(seq 1 "$MAX_TRIES"); do
    say "start $n (try $try/$MAX_TRIES)"
    bash "$S/scripts/chain.sh" "stagec_$n" "$jf" "$CAP" --workers "$W1" --workers3 "$W3" >> "$S/logs/tune_judge_$n.out" 2>&1
    rc=$?
    say "$n (try $try/$MAX_TRIES) exit $rc"
    [ "$rc" -eq 0 ] && break
    [ "$rc" -ge 2 ] && break
  done
  [ "$rc" -eq 0 ] || { touch "$L/TUNE_JUDGE_${LANE}_FAILED"; exit 1; }
done
touch "$L/TUNE_JUDGE_${LANE}_DONE"
