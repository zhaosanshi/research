#!/bin/bash
# sel_queue.sh -- main session (Claude Fable 5.2), 2026-12-03 Beijing. For ONE model, runs the answer generation of
# the E / C selection that needs no judge, through sel_run.sh (the only program here that touches a GPU):
#   1. TriviaQA sel808 baseline answers (the unmodified model), when raw/MODEL/triv/sel808/x.json is absent;
#   2. for every direction in SEL_DIRS (default "E C"): every grid cell that has no COMPLETE tune_answers record,
#      in chunks of SEL_CHUNK cells (default 16), one sel_run.sh call per chunk.
# The order (TriviaQA baseline, E, C) is scheduling only; it changes no answer and no choice (rule section 7).
#
# What is still missing is read from the RECORDS before every chunk, never from DONE markers: a chunk whose launcher
# failed, or whose adoption refused a cell, simply leaves its cells missing. The queue stops with
# QUEUE_<MODEL>_FAILED as soon as a chunk adds no complete record (no progress), and writes QUEUE_<MODEL>_DONE when
# nothing is missing. A failed TriviaQA baseline step is logged and marked (QUEUE_<MODEL>_TRIV808_FAILED) and does
# not hold back the tune cells.
# Stop request: touch Iteration_01/results/sel_1203/logs/QUEUE_STOP  (checked before the TriviaQA step and before
# every chunk; the running chunk finishes, nothing is killed). The queue then exits with code 3, so a loop over
# several models written as  `for m in A B C; do sel_queue.sh $m || [ $? -ne 3 ] || break; done`  stops as well.
#
# usage (host, from /data/sanshizhao/Truth_Decoupling):
#   [CARDS="0 1"] [SEL_CHUNK=16] [SEL_DIRS="E C"] [DRYRUN=1] bash Iteration_01/code/select/sel_queue.sh MODEL
#   DRYRUN=1 prints what is missing and the first chunk of every direction; nothing is started or written.
# Log: Iteration_01/results/sel_1203/logs/queue_<MODEL>.log
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
NG=${1:?model}
SEL=Iteration_01/code/select
OUTR=Iteration_01/results/sel_1203
LOGD=$OUTR/logs
CHUNK=${SEL_CHUNK:-16}; DIRS=${SEL_DIRS:-E C}; DRY=${DRYRUN:-0}
die() { echo "sel_queue: $*" >&2; exit 2; }
[[ $NG =~ ^[A-Za-z0-9._-]+$ ]] || die "model name $NG"
[[ $CHUNK =~ ^[0-9]+$ ]] && [ "$CHUNK" -ge 1 ] || die "SEL_CHUNK $CHUNK"
for d in $DIRS; do case $d in E|C) ;; *) die "direction $d" ;; esac; done

declare -A V
while IFS= read -r line; do V[${line%%=*}]=${line#*=}; done < <(python3 -I -B $SEL/sel_adopt.py shellvars $NG) || die "shellvars"
[[ ${V[NL]:-} =~ ^[0-9]+$ ]] || die "config lookup failed for $NG"

QLOG=$LOGD/queue_$NG.log
if [ "$DRY" = 1 ]; then say() { echo "queue $NG (dry): $*"; }
else mkdir -p $LOGD || die "mkdir $LOGD"; say() { echo "$(date '+%F %T') queue $NG: $*" >> $QLOG; }; fi

# grid cells of direction $1 without a complete tune_answers record, as LAYER:STRENGTH, by layer then strength
missing() {
  python3 -I -B - "$SEL" "$OUTR/records" "$NG" "$1" "${V[NL]}" <<'PY'
import json
import os
import sys
sel, rec, model, direction, n_layers = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
sys.path.insert(0, sel)
import sel_rule
for layer in sel_rule.candidate_layers(n_layers):
    for strength in sel_rule.GRID[direction]:
        p = os.path.join(rec, model, sel_rule.cell_id(direction, layer, strength), "tune_answers.json")
        done = False
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                done = json.load(f).get("status") == "complete"
        if not done:
            print("%d:%g" % (layer, strength))
PY
}

if [ "$DRY" != 1 ]; then
  mkdir $LOGD/.queue_$NG 2>/dev/null || die "a queue for $NG is already active ($LOGD/.queue_$NG)"
  trap 'rmdir $LOGD/.queue_$NG 2>/dev/null' EXIT
  rm -f $LOGD/QUEUE_${NG}_DONE $LOGD/QUEUE_${NG}_FAILED $LOGD/QUEUE_${NG}_TRIV808_FAILED
  say "start; directions [$DIRS]; chunk $CHUNK; cards [${CARDS:-config}]; queue sha256 $(sha256sum $0 | cut -c1-16)"
fi

# ---- 1. TriviaQA sel808 baseline answers
X808=$OUTR/raw/$NG/triv/sel808/x.json
if [ "$DRY" != 1 ] && [ -e $LOGD/QUEUE_STOP ]; then
  say "QUEUE_STOP present; nothing started"; exit 3     # 3 = stopped on request (a caller's loop must not go on)
elif [ -e $X808 ]; then
  say "TriviaQA sel808 baseline answers already present"
elif [ "$DRY" = 1 ]; then
  say "would run: SEL_TRIV_SPLITS=sel808 bash $SEL/sel_run.sh $NG x triv"
else
  say "TriviaQA sel808 baseline answers"
  SEL_TRIV_SPLITS=sel808 SEL_TAG=q_${NG}_x_triv808 bash $SEL/sel_run.sh $NG x triv; rc=$?
  if [ $rc -ne 0 ]; then
    say "TriviaQA sel808 baseline step ended with rc $rc (see sel_q_${NG}_x_triv808.log); the tune cells go on"
    touch $LOGD/QUEUE_${NG}_TRIV808_FAILED
  fi
fi

# ---- 2. tune answers, direction by direction, chunk by chunk
for D in $DIRS; do
  prev=-1
  while :; do
    if [ -e $LOGD/QUEUE_STOP ]; then say "QUEUE_STOP present; stopping before the next chunk"; exit 3; fi
    out=$(missing $D) || { say "$D: cannot list the missing cells"; [ "$DRY" = 1 ] || touch $LOGD/QUEUE_${NG}_FAILED; exit 1; }
    M=(); [ -n "$out" ] && mapfile -t M <<< "$out"
    n=${#M[@]}
    if [ $n -eq 0 ]; then say "$D: every grid cell has a complete tune_answers record"; break; fi
    cells=("${M[@]:0:$CHUNK}")
    if [ "$DRY" = 1 ]; then say "$D: $n cells missing; first chunk (${#cells[@]}): ${cells[*]}"; break; fi
    if [ $n -eq $prev ]; then
      say "$D: no progress, still $n cells missing after the last chunk; stopping"
      touch $LOGD/QUEUE_${NG}_FAILED; exit 1
    fi
    prev=$n
    TAGC=q_${NG}_${D}_tune_$(date +%m%d_%H%M%S)
    say "$D: $n cells missing; chunk $TAGC (${#cells[@]}): ${cells[*]}"
    SEL_TAG=$TAGC bash $SEL/sel_run.sh $NG $D tune "${cells[@]}"; rc=$?
    if [ $rc -ne 0 ]; then
      say "chunk $TAGC ended with rc $rc; adopting whatever it finished"
      docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -w /workspace/Truth_Decoupling truth_dec \
        python3 -I -B $SEL/sel_adopt.py adopt $NG --kinds tune_answers >> $QLOG 2>&1 || say "adoption after the failed chunk failed as well"
    fi
  done
done
[ "$DRY" = 1 ] && exit 0
say "done: nothing missing for [$DIRS]"
touch $LOGD/QUEUE_${NG}_DONE
