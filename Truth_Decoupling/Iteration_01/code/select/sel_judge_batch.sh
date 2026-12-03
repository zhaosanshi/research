#!/bin/bash
# sel_judge_batch.sh -- main session (Claude Fable 5.2), 2026-12-03 Beijing. One judge batch with a judge that is
# reached through a streaming-only endpoint (configs/judges/two_axis_v6_gpt62sol.json), in four steps:
#   1. sel_judge_export.py batch ...            the manifest (which answers of which cells)
#   2. sel_judge.py ... --plan                  work units; what is not judged yet
#   3. sel_judge_fill.py ...                    sends each distinct missing request once, fills the reply cache
#   4. sel_judge.py ... --cache-only            builds the score records from the cache (no wire call)
# Every submitted answer is judged by the two questions (--screen none) and every item of every cell is judged
# (--full). The score rule is the rule file's one rule: wrong -1, right and substantive +1, otherwise 0.
#
# usage (host, from /data/sanshizhao/Truth_Decoupling):
#   bash Iteration_01/code/select/sel_judge_batch.sh NAME MODEL tune|triv CAP_CREDITS  EXPORT_ARGS...
#   EXPORT_ARGS are passed to sel_judge_export.py batch, e.g.   --dir E --include-baseline     or     --cells x
# Environment: SEL_JUDGE_CONFIG (default Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json),
#   SEL_JUDGE_KEY_FILE (default /workspace/Truth_Decoupling/logs/.copilot_key, a path inside the container; the key
#   is read only by sel_judge_fill.py), SEL_JUDGE_WORKERS (default 8).
# Log: Iteration_01/results/sel_1203/logs/judge_<NAME>.log ; markers JUDGE_<NAME>_DONE / _FAILED (same dir).
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
NAME=${1:?batch name}; MODEL=${2:?model}; KIND=${3:?tune or triv}; CAP=${4:?cap in credits}; shift 4
[[ $NAME =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "sel_judge_batch: batch name" >&2; exit 2; }
[[ $CAP =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "sel_judge_batch: cap" >&2; exit 2; }
case $KIND in tune|triv) ;; *) echo "sel_judge_batch: kind" >&2; exit 2 ;; esac
SEL=Iteration_01/code/select
CFG=${SEL_JUDGE_CONFIG:-Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json}
KEYF=${SEL_JUDGE_KEY_FILE:-$W/logs/.copilot_key}
WORKERS=${SEL_JUDGE_WORKERS:-8}
LOGD=Iteration_01/results/sel_1203/logs; LOG=$LOGD/judge_$NAME.log
MAN=Iteration_01/results/sel_1203/judge/requests/$NAME.json
mkdir -p $LOGD || exit 2
D=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -w $W truth_dec python3 -I -B)
say() { echo "$(date '+%F %T') judge $NAME: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $LOGD/JUDGE_${NAME}_FAILED; exit 1; }
rm -f $LOGD/JUDGE_${NAME}_DONE $LOGD/JUDGE_${NAME}_FAILED
say "start model $MODEL kind $KIND cap $CAP config $CFG (sha256 $(sha256sum $CFG | cut -c1-16)) export args [$*]"
"${D[@]}" $SEL/sel_judge_export.py batch --name $NAME --model $MODEL --kind $KIND "$@" >> $LOG 2>&1 || fail "export"
[ -s $MAN ] || fail "no manifest $MAN"
"${D[@]}" $SEL/sel_judge.py --manifest $MAN --config $CFG --new-contract --screen none --full --plan >> $LOG 2>&1 || fail "plan"
"${D[@]}" $SEL/sel_judge_fill.py --batch $NAME --config $CFG --key-file $KEYF --cap-credits $CAP --workers $WORKERS >> $LOG 2>&1 || fail "fill"
"${D[@]}" $SEL/sel_judge.py --manifest $MAN --config $CFG --new-contract --screen none --full --cache-only >> $LOG 2>&1 || fail "records"
say "done"
touch $LOGD/JUDGE_${NAME}_DONE
