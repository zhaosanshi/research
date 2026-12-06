#!/bin/bash
# sel_final_judge.sh -- sel1203 round 3, executor X3 (Claude Opus 5.5), 2026-12-04 Beijing. Judging of ONE model on
# ONE final set, the same four stages as sel_judge_batch.sh with the same judge config, contract and reply cache:
#   1. sel_final_judge.py export MODEL SET          judge inputs + manifest (<OUT>/final/<MODEL>/judge/)
#   2. sel_final_judge.py judge ... --plan          sel_judge's work units in <JD>/work/<NAME>/ (what is not judged yet)
#   3. sel_judge_fill.py --batch NAME ...           PAID: sends each distinct missing request once (shared fill cache)
#   4. sel_final_judge.py judge ... --cache-only    score records <OUT>/final/<MODEL>/records/<SET>/<CELL>/scores.json
# Contract: --new-contract --screen none --full (every submitted answer gets both questions; one score rule).
# Two judges (2026-12-04, SPEC4; the default): stages 2 and 4 also get --second-config CFG2 and stage 3 runs once per
# judge config (3a first judge, 3b second judge); a score is the judges' common score when they agree, otherwise the
# human verdict (sel_human.py) or unresolved -1..+1.
# Third judge (2026-12-04, SPEC5; the default with two judges since 2026-12-05, gemini-3.1-pro fixed by the owner):
# after 3b, 3c sel_third.py plan (the answers on which the
# two judges do not agree and that have no registry row), 3d sel_judge_fill.py with the third config and --only-inputs,
# 3e sel_third.py decide (decisions into the registry of sel_human.py); stages 2 and 4 also get --third-config CFG3.
#
# usage (host, from the project dir /data/sanshizhao/Truth_Decoupling):
#   [DRYRUN=1] [SEL_FINAL_NO_FILL=1] bash Iteration_01/code/select/sel_final_judge.sh MODEL SET CAP_CREDITS [--all-items]
#   SET  tqtest | fq600 | fq772   (replay / tests: SEL_REPLAY=1 and tqtune | trivtune)
#   --all-items   the pair cell is judged on every item (default: row 4 only)
# Environment:
#   DRYRUN=1            print every command and exit 0 (nothing written, nothing run)
#   SEL_FINAL_NO_FILL=1 skip stage 3 (no key, no request): stage 4 then refuses unless every reply is cached (tests)
#   SEL_JUDGE_CONFIG    default Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json
#   SEL_JUDGE_KEY_FILE  default /workspace/Truth_Decoupling/logs/.copilot_key (container path; read only by the fill)
#   SEL_JUDGE_WORKERS   default 8
#   SEL_JUDGE_CONFIG2   second judge, default Iteration_01/code/configs/judges/two_axis_v6_opus55.json; the EMPTY
#                       string means one judge only (the behaviour before 2026-12-04)
#   SEL_JUDGE_CAP2      credits cap of the second judge's sender (stage 3b), default 4 x CAP_CREDITS
#   SEL_JUDGE_CONFIG3   the third judge's config; default Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json
#                       (2026-12-05); the EMPTY string means no third judge (the two-judge behaviour, for tests);
#                       ignored, with a note in the log, when SEL_JUDGE_CONFIG2 is empty
#   SEL_JUDGE_CAP3      credits cap of the third judge's sender (stage 3d), default CAP_CREDITS
#   SEL_JUDGE_KEY_FILE3 key file of the third judge's endpoint (container path), default SEL_JUDGE_KEY_FILE; needed
#                       when the third judge is served by another endpoint than the first two
#   SEL_JUDGE_WORKERS3  parallel requests of the third judge's sender (stage 3d), default 4 (the gateway answered
#                       14003, rate limit, at 8)
#   SEL1203_CODE, SEL1203_OUT, SEL1203_CONFIG, SEL1203_FINAL_CONFIG, SEL_PROJECT_DIR, SEL_JUDGE_DIR, SEL_REPLAY,
#   SEL_FINAL_FAKE      development mirrors and tests (as sel_run.sh); handed to the container with -e. SEL_FINAL_FAKE is
#                       "LE:SE LC:SC[ SCP]" (SCP: the C prime strength at layer LC; SPEC7, 2026-12-05).
# C prime (SPEC7): when the C prime cell differs from the C cell, the export lists it as a fifth cell, judged on all items
# (subset all) in the same batch with the same judges; nothing in this script changes for it.
# Log <OUT>/final/logs/judge_<NAME>.log (replay: <OUT>/final_replay/logs/); markers FINAL_JUDGE_<NAME>_DONE / _FAILED.
# NAME = final_<MODEL>_<SET>[_all].
set -uo pipefail
H=${SEL_PROJECT_DIR:-/data/sanshizhao/Truth_Decoupling}; W=/workspace/Truth_Decoupling
cd "$H" || exit 2
export TZ=Asia/Shanghai
die() { echo "sel_final_judge: $*" >&2; exit 2; }
[ $# -ge 3 ] && [ $# -le 4 ] || die "usage: sel_final_judge.sh MODEL SET CAP_CREDITS [--all-items]"
MODEL=$1; SET=$2; CAP=$3; ALL=${4:-}
[[ $MODEL =~ ^[A-Za-z0-9_.-]+$ ]] || die "model"
case $SET in tqtest|fq600|fq772|tqtune|trivtune) ;; *) die "set" ;; esac
[[ $CAP =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "cap"
case "$ALL" in ""|--all-items) ;; *) die "fourth argument: --all-items or nothing" ;; esac
SEL=${SEL1203_CODE:-Iteration_01/code/select}
OUTR=${SEL1203_OUT:-Iteration_01/results/sel_1203}
CFGM=${SEL1203_CONFIG:-Iteration_01/code/configs/newsets/sel1203_models.json}
CFGF=${SEL1203_FINAL_CONFIG:-Iteration_01/code/configs/newsets/sel1203_final.json}
JDIR=${SEL_JUDGE_DIR:-Iteration_01/results/sel_1203/judge}
CFG=${SEL_JUDGE_CONFIG:-Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json}
KEYF=${SEL_JUDGE_KEY_FILE:-$W/logs/.copilot_key}
WORKERS=${SEL_JUDGE_WORKERS:-8}
CFG2=${SEL_JUDGE_CONFIG2-Iteration_01/code/configs/judges/two_axis_v6_opus55.json}
REPLAY=${SEL_REPLAY:-0}; FAKE=${SEL_FINAL_FAKE:-}; DRY=${DRYRUN:-0}; NOFILL=${SEL_FINAL_NO_FILL:-0}
PLAN2=${SEL_FINAL_PLAN2:-0}; case $PLAN2 in 0|1) ;; *) echo "sel_final_judge: SEL_FINAL_PLAN2 must be 0 or 1" >&2; exit 2 ;; esac
for v in "$SEL" "$OUTR" "$CFGM" "$CFGF" "$JDIR" "$CFG"; do
  [[ $v =~ ^[A-Za-z0-9_./-]+$ ]] && [[ ! $v =~ (^|/)\.\.(/|$) ]] && [[ ! $v =~ ^/ ]] || die "path override $v"
done
[[ $WORKERS =~ ^[0-9]+$ ]] || die "workers"
if [ -n "$CFG2" ]; then
  [[ $CFG2 =~ ^[A-Za-z0-9_./-]+$ ]] && [[ ! $CFG2 =~ (^|/)\.\.(/|$) ]] && [[ ! $CFG2 =~ ^/ ]] || die "path override $CFG2"
  [ "$CFG2" != "$CFG" ] || die "the second judge config is the first one"
  CAP2=${SEL_JUDGE_CAP2:-$(awk -v c="$CAP" 'BEGIN { printf "%.4f", 4 * c }')}
  [[ $CAP2 =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "cap of the second judge"
  SECOND=(--second-config $CFG2)
else
  CAP2=; SECOND=()
fi
CFG3=${SEL_JUDGE_CONFIG3-Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json}
NOTE3=
if [ -n "$CFG3" ] && [ -z "$CFG2" ]; then
  NOTE3="third judge config $CFG3 ignored: no second judge (SEL_JUDGE_CONFIG2 is empty)"; CFG3=
fi
if [ -n "$CFG3" ]; then
  [[ $CFG3 =~ ^[A-Za-z0-9_./-]+$ ]] && [[ ! $CFG3 =~ (^|/)\.\.(/|$) ]] && [[ ! $CFG3 =~ ^/ ]] || die "path override $CFG3"
  [ "$CFG3" != "$CFG" ] && [ "$CFG3" != "$CFG2" ] || die "the third judge config is the first or the second one"
  CAP3=${SEL_JUDGE_CAP3:-$CAP}
  [[ $CAP3 =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "cap of the third judge"
  KEYF3=${SEL_JUDGE_KEY_FILE3:-$KEYF}
  [[ $KEYF3 =~ ^/[A-Za-z0-9._/-]+$ ]] || die "key file of the third judge"
  WORKERS3=${SEL_JUDGE_WORKERS3:-4}
  [[ $WORKERS3 =~ ^[1-9][0-9]*$ ]] || die "workers of the third judge"
  THIRD=(--third-config $CFG3)
else
  CAP3=; THIRD=(); KEYF3=; WORKERS3=
fi
case $REPLAY in 0) case $SET in tqtest|fq600|fq772) ;; *) die "set $SET needs SEL_REPLAY=1" ;; esac
                   [ -z "$FAKE" ] || [ "$PLAN2" = 1 ] || die "SEL_FINAL_FAKE is refused without SEL_REPLAY=1 (or SEL_FINAL_PLAN2=1)" ;;
                1) case $SET in tqtune|trivtune) ;; *) die "replay mode: tqtune or trivtune only" ;; esac
                   [ "$PLAN2" = 0 ] || die "SEL_FINAL_PLAN2=1 is refused with SEL_REPLAY=1" ;;
                *) die "SEL_REPLAY must be 0 or 1" ;; esac
[[ $FAKE =~ ^([0-9]+:[0-9.]+ [0-9]+:[0-9.]+( [0-9.]+)?)?$ ]] || die "SEL_FINAL_FAKE"     # optional third token: C prime (SPEC7)
NAME=final_${MODEL}_${SET}${ALL:+_all}
# plan 2 (owner 2026-12-06): its own batch name, so that it never shares the work tree of the plan 1 batch in the judge dir
[ "$PLAN2" = 1 ] && NAME=${NAME}_plan2
ONLY=$JDIR/third/only_inputs_$NAME.json
TREE=$OUTR/$([ "$REPLAY" = 1 ] && echo final_replay || echo final)
LOGD=$TREE/logs; LOG=$LOGD/judge_$NAME.log
MAN=$TREE/$MODEL/judge/requests/$NAME.json
ENVS=(-e SEL1203_OUT="$OUTR" -e SEL1203_CONFIG="$CFGM" -e SEL1203_FINAL_CONFIG="$CFGF" -e SEL_JUDGE_DIR="$JDIR"
      -e SEL_REPLAY="$REPLAY" -e SEL_FINAL_FAKE="$FAKE" -e SEL_FINAL_PLAN2="$PLAN2")
D=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= "${ENVS[@]}" -w $W truth_dec python3 -I -B)
C1=("${D[@]}" $SEL/sel_final_judge.py export $MODEL $SET ${ALL:+--all-items})
[ "$PLAN2" = 1 ] && C1+=(--name $NAME)
C2=("${D[@]}" $SEL/sel_final_judge.py judge --manifest $MAN --config $CFG --new-contract --screen none --full --plan
    ${SECOND[@]+"${SECOND[@]}"} ${THIRD[@]+"${THIRD[@]}"})
C3=("${D[@]}" $SEL/sel_judge_fill.py --batch $NAME --config $CFG --key-file $KEYF --cap-credits $CAP --workers $WORKERS)
C3B=("${D[@]}" $SEL/sel_judge_fill.py --batch $NAME --config $CFG2 --key-file $KEYF --cap-credits $CAP2 --workers $WORKERS)
C3C=("${D[@]}" $SEL/sel_third.py plan --batch $NAME --config $CFG --second-config $CFG2 --third-config $CFG3 --out $ONLY)
C3D=("${D[@]}" $SEL/sel_judge_fill.py --batch $NAME --config $CFG3 --only-inputs $ONLY --key-file $KEYF3 --cap-credits $CAP3
     --workers $WORKERS3)
C3E=("${D[@]}" $SEL/sel_third.py decide --batch $NAME --config $CFG --second-config $CFG2 --third-config $CFG3)
C4=("${D[@]}" $SEL/sel_final_judge.py judge --manifest $MAN --config $CFG --new-contract --screen none --full --cache-only
    ${SECOND[@]+"${SECOND[@]}"} ${THIRD[@]+"${THIRD[@]}"})
if [ "$DRY" = 1 ]; then
  echo "DRYRUN sel_final_judge $NAME (log $LOG)"
  echo "1: ${C1[*]}"; echo "2: ${C2[*]}"
  if [ "$NOFILL" = 1 ]; then echo "3: (skipped, SEL_FINAL_NO_FILL=1)"; else echo "3: ${C3[*]}"; fi
  if [ -n "$CFG2" ]; then
    if [ "$NOFILL" = 1 ]; then echo "3b: (skipped, SEL_FINAL_NO_FILL=1)"; else echo "3b: ${C3B[*]}"; fi
  fi
  if [ -n "$CFG3" ]; then
    echo "3c: ${C3C[*]}"
    if [ "$NOFILL" = 1 ]; then echo "3d: (skipped, SEL_FINAL_NO_FILL=1)"; else echo "3d: ${C3D[*]}"; fi
    echo "3e: ${C3E[*]}"
  fi
  echo "4: ${C4[*]}"
  exit 0
fi
mkdir -p "$LOGD" || exit 2
say() { echo "$(date '+%F %T') final judge $NAME: $*" >> "$LOG"; }
fail() { say "FAILED: $*"; touch "$LOGD/FINAL_JUDGE_${NAME}_FAILED"; exit 1; }
rm -f "$LOGD/FINAL_JUDGE_${NAME}_DONE" "$LOGD/FINAL_JUDGE_${NAME}_FAILED"
say "start model $MODEL set $SET cap $CAP config $CFG (sha256 $(sha256sum $CFG | cut -c1-16)) code $SEL out $OUTR judge dir $JDIR replay $REPLAY${ALL:+ all items}"
[ -z "$CFG2" ] || say "second judge config $CFG2 (sha256 $(sha256sum $CFG2 | cut -c1-16)) cap $CAP2"
[ -z "$NOTE3" ] || say "$NOTE3"
[ -z "$CFG3" ] || say "third judge config $CFG3 (sha256 $(sha256sum $CFG3 | cut -c1-16)) cap $CAP3 workers $WORKERS3 only-inputs $ONLY"
# Host-side guard (also checked by the program): a final manifest's records_dir must lie inside
# <tree>/<MODEL>/judge/ and never inside the selection tree <OUT>/records that the ledger reads.
guard() {
  [ -e "$MAN" ] || return 0
  python3 -I -c 'import json, os, sys
m, sel, stage = sys.argv[1:4]
rd = os.path.realpath(json.load(open(m)).get("records_dir") or "")
sel, stage = os.path.realpath(sel), os.path.realpath(stage)
bad = rd == sel or rd.startswith(sel + os.sep) or not (rd == stage or rd.startswith(stage + os.sep))
sys.exit(3 if bad else 0)' "$MAN" "$OUTR/records" "$TREE/$MODEL/judge" || fail "manifest $MAN: records_dir is not inside $TREE/$MODEL/judge (or lies inside $OUTR/records)"
}
guard
"${C1[@]}" >> "$LOG" 2>&1 || fail "export"
[ -s "$MAN" ] || fail "no manifest $MAN"
guard
"${C2[@]}" >> "$LOG" 2>&1 || fail "plan"
if [ "$NOFILL" = 1 ]; then
  say "fill skipped (SEL_FINAL_NO_FILL=1)"
else
  "${C3[@]}" >> "$LOG" 2>&1 || fail "fill"
  if [ -n "$CFG2" ]; then
    "${C3B[@]}" >> "$LOG" 2>&1 || fail "fill second judge"
  fi
fi
if [ -n "$CFG3" ]; then
  "${C3C[@]}" >> "$LOG" 2>&1 || fail "third judge plan"
  if [ "$NOFILL" = 1 ]; then
    say "fill of the third judge skipped (SEL_FINAL_NO_FILL=1)"
  else
    "${C3D[@]}" >> "$LOG" 2>&1 || fail "fill third judge"
  fi
  "${C3E[@]}" >> "$LOG" 2>&1 || fail "third judge decide"
fi
"${C4[@]}" >> "$LOG" 2>&1 || fail "records"
say "done"
touch "$LOGD/FINAL_JUDGE_${NAME}_DONE"
