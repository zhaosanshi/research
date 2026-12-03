#!/bin/bash
# trivsel_judge_chain_1203.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Judge the sel808 generations of one
# model through trivsel_judge_1203.py (via trivsel_jx_1203.sh): wait for the generation marker, export_ord STEM ARMS,
# prep the K chunks (no API), then K pay lanes side by side (metered; each lane only starts / restarts off-peak, the
# meter refuses any call inside a peak and the lane retries after the peak; the official llm pass is resumable and
# every paid reply is in the cache), joint audit, score, table.
# Weekday peaks (Beijing): 08:30-12:00 and 14:00-18:00; lanes do not start in [08:20, 12:00) or [13:50, 18:00).
# usage (host, project dir): bash Iteration_01/diag/trivsel_judge_chain_1203.sh MODEL STEM GEN_MARKER K ARM...
# Markers Iteration_01/results/trivsel_1203/TRIVSEL_JUDGE_<MODEL>_<STEM>_DONE / _FAILED; log logs/chain_<MODEL>_<STEM>.log
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
M=${1:?model}; STEM=${2:?stem}; GM=${3:?generation marker}; K=${4:?chunks}; shift 4
[ $# -ge 1 ] || { echo "no arms" >&2; exit 2; }
T=Iteration_01/results/trivsel_1203; L=Iteration_01/logs/newsets_20261119
LOG=$T/logs/chain_${M}_${STEM}.log; mkdir -p $T/logs
JX="bash Iteration_01/diag/trivsel_jx_1203.sh $M"
say() { echo "$(date '+%F %T') $M $STEM: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $T/TRIVSEL_JUDGE_${M}_${STEM}_FAILED; exit 1; }
peak() { local d hm; d=$(date +%u); hm=$((10#$(date +%H%M))); [ $d -le 5 ] && { { [ $hm -ge 820 ] && [ $hm -lt 1200 ]; } || { [ $hm -ge 1350 ] && [ $hm -lt 1800 ]; }; }; }
wait_offpeak() { while peak; do sleep 60; done; }
rm -f $T/TRIVSEL_JUDGE_${M}_${STEM}_DONE $T/TRIVSEL_JUDGE_${M}_${STEM}_FAILED
say "start; chain sha256 $(sha256sum $0 | cut -c1-16); judge sha256 $(sha256sum Iteration_01/diag/trivsel_judge_1203.py | cut -c1-16); arms $*"
until [ -e $L/$GM ]; do [ -e $L/${GM%_DONE}_FAILED ] && fail "generation failed"; sleep 30; done
say "generation marker $GM present"
[ -e $T/$M/judge/inputs/$STEM.json ] || $JX $STEM export_ord $STEM "$@" >> $LOG 2>&1 || fail export
SRCS=(); for ((k=0; k<K; k++)); do SRCS+=("$STEM@${k}of$K"); done
$JX $STEM prep "${SRCS[@]}" >> $LOG 2>&1 || fail prep
say "prep done"
lane() {
  local s=$1 n=0
  while :; do
    wait_offpeak
    if $JX $STEM pay "$s" >> $T/logs/lane_${M}_${s//@/_}.log 2>&1; then say "paid $s"; return 0; fi
    n=$((n + 1)); say "pay $s stopped (try $n)"
    [ $n -ge 8 ] && return 1
    sleep 120
  done
}
PIDS=()
for s in "${SRCS[@]}"; do lane "$s" & PIDS+=($!); done
ok=1; for p in "${PIDS[@]}"; do wait $p || ok=0; done
[ $ok = 1 ] || fail "a pay lane gave up"
wait_offpeak
$JX $STEM joint $STEM >> $LOG 2>&1 || fail joint
$JX $STEM score "${SRCS[@]}" >> $LOG 2>&1 || fail score
$JX $STEM table $STEM $K >> $LOG 2>&1 || fail table
say "done"
touch $T/TRIVSEL_JUDGE_${M}_${STEM}_DONE
