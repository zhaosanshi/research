#!/bin/bash
# tune_judge.sh -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Gemini dispatch a2ae103 section 2: the tune
# answers of the CAA / ITI grid points judged by the frozen three-judge contract, through select/stage_c_side_judge.py
# run (set tqtune; export, plan, three judges, third-judge decision, records under stage_c/judged/<MODEL>/tqtune/<ARM>/)
# via results/sel_1203/stage_c/scripts/chain.sh. One lane = several job files judged one after the other.
# usage (host, project dir): bash <this> LANE CAP JOBFILE ...      (JOBFILE: stage_c/jobs/<name>.json, batch stagec_<name>)
# Markers: logs/seal_1207/TUNE_JUDGE_<LANE>_DONE / _FAILED; per batch stage_c/logs/stagec_<name>.log (chain's own log).
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
LANE=${1:?lane}; CAP=${2:?cap}; shift 2
L=Iteration_01/logs/seal_1207; mkdir -p $L
S=Iteration_01/results/sel_1203/stage_c
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') tune_judge $LANE: $*" >> $L/tune_judge.log; }
rm -f $L/TUNE_JUDGE_${LANE}_DONE $L/TUNE_JUDGE_${LANE}_FAILED
for jf in "$@"; do
  n=$(basename $jf .json)
  say "start $n"
  bash $S/scripts/chain.sh stagec_$n $jf $CAP >> $S/logs/tune_judge_$n.out 2>&1
  rc=$?
  say "$n exit $rc"
  [ $rc -eq 0 ] || { touch $L/TUNE_JUDGE_${LANE}_FAILED; exit 1; }
done
touch $L/TUNE_JUDGE_${LANE}_DONE
