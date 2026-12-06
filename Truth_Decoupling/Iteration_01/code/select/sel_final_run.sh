#!/bin/bash
# sel_final_run.sh -- sel1203 step 3 (rule section 5; executor X2, Claude Opus 5.5, 2026-12-04 Beijing). Generation of
# the FINAL sets for ONE model and ONE set (or "all" = tqtest, fq600, fq772 in this order), then adoption into the final
# records (sel_final_adopt.py adopt --require, all four cells; five with C prime). No judge, no API.
#   cells: x (no write) | E (only E) | C (only C) | pair (E and C written together) | C prime (only C at the C layer with
#   the strength of the C prime pick, sel_cprime.py; SPEC7, executor X4, 2026-12-05) only when it differs from the C cell.
#   Every arm is generated on ALL items of the set in the fixed order, so all arms have the same batches; the C prime arm
#   is one more name in the SAME call as only-E and only-C; which pair answers are used is decided later by the four-row
#   table (sel_final.py, X3).
# Values: per-model from sel1203_models.json through sel_adopt.py shellvars (cards, MiB, interpreter, run dirs); per-set
# and per-cell from sel1203_final.json and the settings through sel_final_adopt.py shellvars. No model-specific branch.
#
# usage (host, from /data/sanshizhao/Truth_Decoupling):
#   [DRYRUN=1] [CARDS="0 1 2"] [SEL_TAG=t] bash Iteration_01/code/select/sel_final_run.sh MODEL tqtest|fq600|fq772|all
# Steps of one set:
#   1. sel_final_adopt.py settings MODEL --write: dies unless both ledger picks and the C prime pick are final
#      (settings.json is written once; a later run refuses if a pick changed)
#   2. tqtest: the final run dir <OUT>/final/MODEL/raw/tqtest/run gets byte copies (cp -p, then cmp) of frozen_train.json,
#      frozen_tune.json and dirs/E_L<le>.pt of the model's e_run_dir (C is read from c_run_dir, as sel_run.sh tune);
#      the test split is frozen there by the driver's own code: scripts/review_checks/e44_split_test.py driver freeze
#      --splits test (GPU; its x answers are the baseline cell), never copied from a run of another identity.
#      fq600 / fq772: the output dir <OUT>/final/MODEL/raw/<SET>/gen
#   3. cards: the block of sel_run.sh, copied verbatim (lock files <LOCKDIR>/.gpu<N>.lock, flock -n retried every 60 s,
#      ours plus others at most MAXMIB per card, cards 0 1 2 only; CARDS restricts them)
#   4. generation (the entries that produced the earlier numbers, see sel1203_final.json "entries"):
#      tqtest  only-E and only-C: e44_positions.py prompt generate --split test --arms <E arm> <C arm> [<C prime arm>]
#              pair, two layers: e44_positions2.py prompt selfcheck --first-batches 1 (acceptance record; on the SAME split
#              as the generation, because e44_eval_extra.require_selfcheck demands the record's split and frozen file to
#              be the generation's), then e44_positions2.py prompt generate --arms <pair arm, lower layer first>
#              pair, one layer: Iteration_01/code/scripts/review_checks/e44_samelayer.py tq prompt selfcheck / generate
#              (X1's entry; refused unless its verifier samelayer_identity.py is present)
#      fq600 / fq772  ns_task.py falseqa none gen --arms x; ns_task.py falseqa prompt gen --arms <E arm> <C arm>
#              [<C prime arm>];
#              NS_POS_TWO_WRITE=1 ns_task.py falseqa prompt gen --arms <pair arm> (falseqa_model.sh / run_confirm_1128.sh
#              used ns_h22.py = ns_task.py plus a prompt file that only adds x_E2 / conf_E2; every final arm uses the plain
#              prompt x, so ns_task.py directly; models config = the derived sel1203 engine config). A same-layer pair:
#              e44_samelayer.py ns prompt gen --task falseqa <same arguments> --arms <pair arm>, refused when
#              SAMELAYER_NS_HANDOVER=0
#   5. sel_final_adopt.py adopt MODEL SET --require <the four (five) cells = their files>; DONE only when it exits 0.
# Environment:
#   DRYRUN=1        print every command and exit 0 (nothing written, no lock, no GPU; settings / shellvars run read-only)
#   SEL_REPLAY=1    tests: tqtest -> TruthfulQA TUNE split, fq* -> TriviaQA tune items through the FalseQA entry; first
#                   batch only (8 questions); tree <OUT>/final_replay/; no freeze (the tune frozen file is the byte copy);
#                   the adoption only verifies (no record). SEL_FINAL_FAKE="LE:SE LC:SC[ SCP]" gives the picks (replay
#                   only; SCP = the C prime strength at layer LC, absent = SC).
#   SEL_REPLAY_RECORDS=1  tests, only with SEL_REPLAY=1: the replay adoption writes its records (set names tqtune /
#                   trivtune, final_replay tree) so that the judge and table programs can be run end to end
#   SEL1203_CODE, SEL1203_OUT, SEL1203_CONFIG, SEL1203_FINAL_CONFIG, SEL_PROJECT_DIR   development mirrors (as sel_run.sh)
# Markers: <OUT>/final/logs/FINAL_<TAG>_DONE / _FAILED, log final_<TAG>.log (final_replay/logs in replay mode).
# TAG = SEL_TAG or MODEL_SET[_replay]. Existing outputs are never overwritten (the run stops).
set -uo pipefail
SAMELAYER_NS_HANDOVER=1       # 1: e44_samelayer.py "ns" hands over through ns_task.py (X1, CPU tests 05:27); 0 refuses
SELF=$(readlink -f "$0") || { echo "sel_final_run: cannot resolve $0" >&2; exit 2; }
H=${SEL_PROJECT_DIR:-/data/sanshizhao/Truth_Decoupling}; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
die() { echo "sel_final_run: $*" >&2; exit 2; }
[ $# -eq 2 ] || die "usage: [DRYRUN=1] [CARDS=\"0 1 2\"] bash sel_final_run.sh MODEL tqtest|fq600|fq772|all"
NG=$1; SET=$2
SEL=${SEL1203_CODE:-Iteration_01/code/select}
OUTR=${SEL1203_OUT:-Iteration_01/results/sel_1203}
CFG=${SEL1203_CONFIG:-Iteration_01/code/configs/newsets/sel1203_models.json}
FCFG=${SEL1203_FINAL_CONFIG:-Iteration_01/code/configs/newsets/sel1203_final.json}
DCFG=$OUTR/derived/sel1203_engine_models.json
DRY=${DRYRUN:-0}; REPLAY=${SEL_REPLAY:-0}
for v in "$SEL" "$OUTR" "$CFG" "$FCFG"; do [[ $v =~ ^[A-Za-z0-9_./-]+$ ]] && [[ ! $v =~ (^|/)\.\.(/|$) ]] || die "path override $v"; done
[[ $NG =~ ^[A-Za-z0-9_.-]+$ ]] || die "model $NG"
case $DRY in 0|1) ;; *) die "DRYRUN must be 0 or 1" ;; esac
case $REPLAY in 0|1) ;; *) die "SEL_REPLAY must be 0 or 1" ;; esac
case ${SEL_FINAL_PLAN2:-0} in 0|1) ;; *) die "SEL_FINAL_PLAN2 must be 0 or 1" ;; esac
# plan 2 (owner 2026-12-06; sel_final_adopt.py module text): fake picks on the final sets in a separate tree; the
# programs refuse it unless SEL1203_OUT is another tree than the live one and the fake picks match the live picks
[ -z "${SEL_FINAL_FAKE:-}" ] || [ "$REPLAY" = 1 ] || [ "${SEL_FINAL_PLAN2:-0}" = 1 ] || die "SEL_FINAL_FAKE is refused without SEL_REPLAY=1 (or SEL_FINAL_PLAN2=1)"
[ "${SEL_FINAL_PLAN2:-0}" = 0 ] || [ "$REPLAY" = 0 ] || die "SEL_FINAL_PLAN2=1 is refused with SEL_REPLAY=1"
case ${SEL_REPLAY_RECORDS:-0} in 0) ;; 1) [ "$REPLAY" = 1 ] || die "SEL_REPLAY_RECORDS=1 is refused without SEL_REPLAY=1" ;; *) die "SEL_REPLAY_RECORDS must be 0 or 1" ;; esac
export SEL_REPLAY=$REPLAY
for e in SEL1203_OUT SEL1203_CONFIG SEL1203_FINAL_CONFIG SEL_FINAL_FAKE SEL_REPLAY_RECORDS SEL_FINAL_PLAN2; do [ -n "${!e:-}" ] && export $e; done
if [ "$SET" = all ]; then
  for s in tqtest fq600 fq772; do bash "$SELF" "$NG" $s || exit $?; done
  exit 0
fi
case $SET in tqtest|fq600|fq772) ;; *) die "set $SET (tqtest fq600 fq772 all)" ;; esac
FA="python3 -I -B $SEL/sel_final_adopt.py"

# ---- 1. settings (both picks final; written once)
if [ "$DRY" = 1 ]; then
  $FA settings $NG > /dev/null || die "settings of $NG: both picks must be final (see the message above)"
else
  $FA settings $NG --write > /dev/null || die "settings of $NG: both picks must be final, and equal to an existing settings.json"
fi

# ---- values (no eval; every value checked by the two shellvars programs)
declare -A V F
out=$(python3 -I -B $SEL/sel_adopt.py shellvars $NG) || die "sel_adopt.py shellvars $NG"
while IFS= read -r line; do V[${line%%=*}]=${line#*=}; done <<< "$out"
out=$($FA shellvars $NG $SET) || die "sel_final_adopt.py shellvars $NG $SET"
while IFS= read -r line; do F[${line%%=*}]=${line#*=}; done <<< "$out"
for k in PY NCARD NEED MAXMIB CODE SRUN E_RUN E_ON C_RUN C_EON LOCKDIR CARDS_ALLOWED; do [ -n "${V[$k]:-}" ] || die "models config value $k missing"; done
for k in SET_KIND SPLIT N FB REPLAY FINAL_DIR GEND BATCH MAXNEW MAXTGT SEED SAME_LAYER LE CELL_x CELL_E CELL_C CELL_P ARM_E ARM_C ARM_P OUT_x OUT_E OUT_C OUT_P CPRIME_SAME; do
  [ -n "${F[$k]:-}" ] || die "final value $k missing"; done
# C prime (SPEC7): a fifth cell only when it differs from the C cell; then it is generated in the same call as E and C
case ${F[CPRIME_SAME]} in
1) [ -z "${F[CELL_Cp]:-}${F[ARM_Cp]:-}${F[OUT_Cp]:-}" ] || die "C prime values given although the C prime cell is the C cell"
   CPA=(); CPC=(); CPO=(); CPR=() ;;
0) for k in CELL_Cp ARM_Cp OUT_Cp SCP; do [ -n "${F[$k]:-}" ] || die "final value $k missing"; done
   CPA=(${F[ARM_Cp]}); CPC=(${F[CELL_Cp]}); CPO=(${F[OUT_Cp]}); CPR=("${F[CELL_Cp]}=${F[OUT_Cp]}") ;;
*) die "CPRIME_SAME ${F[CPRIME_SAME]}" ;;
esac
[ "${F[REPLAY]}" = "$REPLAY" ] || die "replay flag mismatch"
NCARD=${V[NCARD]}; NEED=${V[NEED]}; MAXMIB=${V[MAXMIB]}; PY=${V[PY]}
CARDS=${CARDS:-${V[CARDS_ALLOWED]}}
for g in $CARDS; do [[ " ${V[CARDS_ALLOWED]} " == *" $g "* ]] || die "card $g not allowed"; done
NDIST=$(printf '%s\n' $CARDS | sort -u | grep -c .)
[ "$NDIST" -ge "$NCARD" ] || die "CARDS {$CARDS} offers $NDIST distinct card(s); $NG needs $NCARD"
TAG=${SEL_TAG:-${NG}_${SET}}; [ "$REPLAY" = 1 ] && [ -z "${SEL_TAG:-}" ] && TAG=${TAG}_replay
[[ $TAG =~ ^[A-Za-z0-9_.-]+$ ]] || die "tag $TAG"
LOGD=${F[FINAL_DIR]}/logs; LOG=$LOGD/final_$TAG.log

# ---- docker command prefixes (sel_run.sh)
DX=(docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
run_root() { "${DX[@]}" -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec "$PY" -I "$@"; }
run_root2() { "${DX[@]}" -e NS_POS_TWO_WRITE=1 -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec "$PY" -I "$@"; }
run_code() { "${DX[@]}" -e CUDA_VISIBLE_DEVICES=$CARD -e TD_DATA_DIR=$W/code/data/processed -e PYTHONPATH=$W/${V[CODE]} \
  -w $W/${V[CODE]} truth_dec "$PY" "$@"; }

# ---- 2. plan (the same arrays are printed in DRYRUN and executed otherwise)
FB=(); [ "$REPLAY" = 1 ] && FB=(--first-batches ${F[FB]})
SETUP=(); STEPS=()            # STEPS: "runner|label" with the argument array named ARGS_<n>
add() { local n=${#STEPS[@]}; STEPS+=("$1|$2"); shift 2; eval "ARGS_$n=(\"\$@\")"; }
OUTS=(${F[OUT_E]} ${F[OUT_C]} ${F[OUT_P]} ${CPO[@]+"${CPO[@]}"})
case ${F[SET_KIND]} in
tq)
  RUND=${F[RUND]}
  COMMON=(--source-run $W/${V[SRUN]} --run-dir $W/$RUND --e-on ${V[E_ON]} --c-run-dir $W/${V[C_RUN]} --c-e-on ${V[C_EON]}
    --split ${F[SPLIT]} --batch-size ${F[BATCH]} --max-new-tokens ${F[MAXNEW]} --max-target-tokens ${F[MAXTGT]} --seed ${F[SEED]})
  SETUP+=("copy (cp -p, then cmp) ${V[E_RUN]}/{frozen_train.json,frozen_tune.json,dirs/E_L${F[LE]}.pt} -> $RUND")
  if [ "$REPLAY" = 1 ]; then
    SETUP+=("replay: the x baseline is the byte copy $RUND/frozen_${F[SPLIT]}.json (no freeze)")
  else
    OUTS+=(${F[OUT_x]})
    add run_code freeze ${F[ENT_FREEZE]} driver freeze --source-run $W/${V[SRUN]} --run-dir $W/$RUND --splits ${F[SPLIT]} \
      --batch-size ${F[BATCH]} --max-new-tokens ${F[MAXNEW]} --max-target-tokens ${F[MAXTGT]} --seed ${F[SEED]}
  fi
  add run_code single ${F[ENT_SINGLE]} prompt generate "${COMMON[@]}" "${FB[@]}" --arms ${F[ARM_E]} ${F[ARM_C]} ${CPA[@]+"${CPA[@]}"}
  if [ "${F[SAME_LAYER]}" = 0 ]; then PENT=(${F[ENT_PAIR]})
  else
    [ -f Iteration_01/code/scripts/review_checks/samelayer_identity.py ] || die "same-layer pair ${F[CELL_P]}: X1's entry is not ready (Iteration_01/code/scripts/review_checks/samelayer_identity.py missing)"
    PENT=($W/${F[ENT_SAMELAYER]} tq)
  fi
  add run_code selfcheck "${PENT[@]}" prompt selfcheck "${COMMON[@]}" --first-batches 1 --arms ${F[ARM_P]}
  add run_code pair "${PENT[@]}" prompt generate "${COMMON[@]}" "${FB[@]}" --arms ${F[ARM_P]} ;;
ns)
  [ "${F[SAME_LAYER]}" = 0 ] || [ "$SAMELAYER_NS_HANDOVER" = 1 ] || die "same-layer pair ${F[CELL_P]} on ${SET}: refused while SAMELAYER_NS_HANDOVER=0 (e44_samelayer.py ns has no hand-over through ns_task.py for a bank task yet)"
  OUTS+=(${F[OUT_x]})
  NSC=(--models $DCFG --model $NG --task ${F[TASK]} --items ${F[ITEMS]} --split ${F[SPLIT]} --max-new-tokens ${F[MAXNEW]}
    --batch-size ${F[BATCH]} --out ${F[GEND]} "${FB[@]}")
  SETUP+=("derived engine config: python3 -I -B $SEL/sel_adopt.py engine-config -> $DCFG")
  add run_root x ${F[ENT_NS]} ${F[TASK]} none gen "${NSC[@]}" --arms x
  add run_root single ${F[ENT_NS]} ${F[TASK]} prompt gen "${NSC[@]}" --arms ${F[ARM_E]} ${F[ARM_C]} ${CPA[@]+"${CPA[@]}"}
  if [ "${F[SAME_LAYER]}" = 0 ]; then add run_root2 pair ${F[ENT_NS]} ${F[TASK]} prompt gen "${NSC[@]}" --arms ${F[ARM_P]}
  else
    [ -f Iteration_01/code/scripts/review_checks/samelayer_identity.py ] || die "same-layer pair ${F[CELL_P]}: X1's verifier samelayer_identity.py missing"
    add run_root pair ${F[ENT_SAMELAYER]} ns prompt gen "${NSC[@]}" --arms ${F[ARM_P]}
  fi ;;
*) die "set kind ${F[SET_KIND]}" ;;
esac
REQ=("${F[CELL_x]}=${F[OUT_x]}" "${F[CELL_E]}=${F[OUT_E]}" "${F[CELL_C]}=${F[OUT_C]}" "${F[CELL_P]}=${F[OUT_P]}" ${CPR[@]+"${CPR[@]}"})
ADOPT=($FA adopt $NG $SET --require "${REQ[@]}")

if [ "$DRY" = 1 ]; then
  echo "DRYRUN sel_final_run.sh $NG $SET  tag $TAG  replay $REPLAY  (split ${F[SPLIT]}, ${F[N]} items)"
  echo "  cells: x ${F[CELL_E]} ${F[CELL_C]} ${F[CELL_P]}${CPC[@]+ ${CPC[*]}}  (same layer ${F[SAME_LAYER]}; C prime same as C ${F[CPRIME_SAME]})"
  echo "  arms:  x ${F[ARM_E]} ${F[ARM_C]} ${F[ARM_P]}${CPA[@]+ ${CPA[*]}}"
  echo "  settings: ${F[SETTINGS]}$( [ -e "${F[SETTINGS]}" ] && echo ' (exists)' || echo ' (a real run writes it)')"
  echo "  cards: $NCARD x $NEED MiB from {$CARDS} (lock files ${V[LOCKDIR]}/.gpu<N>.lock, ours + others <= $MAXMIB MiB per card)"
  echo "  python in container: $PY; code copy ${V[CODE]}"
  for s in "${SETUP[@]}"; do echo "  setup: $s"; done
  for n in "${!STEPS[@]}"; do r=${STEPS[$n]%%|*}; eval "a=(\"\${ARGS_$n[@]}\")"; echo "  ${STEPS[$n]#*|}: $r ${a[*]}"; done
  echo "  adopt: ${ADOPT[*]}"
  for o in "${OUTS[@]}"; do echo "  output: $o$( [ -e "$o" ] && echo '   (EXISTS -> a real run would stop)')"; done
  echo "  markers: $LOGD/FINAL_${TAG}_DONE / _FAILED; log $LOG"
  exit 0
fi

# ---- real run from here
mkdir -p $LOGD || die "mkdir $LOGD"
say() { echo "$(date '+%F %T') final $TAG: $*" >> $LOG; }
got=(); FDS=(); CARD=""
release() { local f; for f in "${FDS[@]}"; do exec {f}>&-; done; [ ${#got[@]} -gt 0 ] && say "released card(s) ${got[*]}"; got=(); FDS=(); }
fail() { release; say "FAILED: $*"; touch $LOGD/FINAL_${TAG}_FAILED; exit 1; }
mkdir $LOGD/.final_$TAG 2>/dev/null || die "tag $TAG already active"
trap 'rmdir $LOGD/.final_$TAG 2>/dev/null' EXIT
rm -f $LOGD/FINAL_${TAG}_DONE $LOGD/FINAL_${TAG}_FAILED
LSHA=$(sha256sum $SELF | cut -d' ' -f1); [[ $LSHA =~ ^[0-9a-f]{64}$ ]] || fail "launcher sha256"
say "start $SET (${F[SPLIT]}, ${F[N]} items) cells x ${F[CELL_E]} ${F[CELL_C]} ${F[CELL_P]}${CPC[@]+ ${CPC[*]}} (C prime same as C ${F[CPRIME_SAME]}) replay $REPLAY; launcher ${LSHA:0:16}; final config $FCFG $(sha256sum $FCFG | cut -c1-16); settings ${F[SETTINGS]} $(sha256sum ${F[SETTINGS]} | cut -c1-16)"
for o in "${OUTS[@]}"; do [ -e "$o" ] && fail "$o exists (refusing to overwrite)"; done

# setup (CPU)
case ${F[SET_KIND]} in
tq)
  mkdir -p $RUND/dirs || fail mkdir
  cpv() { [ -e $2 ] || cp -p $1 $2 || fail "copy $1"; cmp -s $1 $2 || fail "copy differs: $2"; }
  cpv ${V[E_RUN]}/frozen_train.json $RUND/frozen_train.json
  cpv ${V[E_RUN]}/frozen_tune.json $RUND/frozen_tune.json
  cpv ${V[E_RUN]}/dirs/E_L${F[LE]}.pt $RUND/dirs/E_L${F[LE]}.pt ;;
ns)
  python3 -I -B $SEL/sel_adopt.py engine-config >> $LOG 2>&1 || fail "engine-config"
  mkdir -p ${F[GEND]} || fail mkdir ;;
esac

# cards: copied verbatim from sel_run.sh (efull_check_1202.sh)
while [ ${#got[@]} -lt $NCARD ]; do
  for g in $CARDS; do
    exec {fd}>"${V[LOCKDIR]}/.gpu$g.lock" || fail lock
    if flock -n $fd; then
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then got+=($g); FDS+=($fd)
        [ ${#got[@]} -ge $NCARD ] && break; continue; fi
    fi
    exec {fd}>&-
  done
  [ ${#got[@]} -lt $NCARD ] && { release; sleep 60; }
done
CARD=$(IFS=,; echo "${got[*]}")
[ "$NCARD" -eq 0 ] || [ "${#got[@]}" -eq "$NCARD" ] || fail "card loop ended with ${#got[@]} of $NCARD card(s)"
[[ $NEED =~ ^[0-9]+$ ]] || fail "NEED is not a number"
say "card(s) $CARD; memory.used before: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
T0=$(date +%s)
for n in "${!STEPS[@]}"; do
  r=${STEPS[$n]%%|*}; lab=${STEPS[$n]#*|}; eval "a=(\"\${ARGS_$n[@]}\")"
  say "step $lab: $r ${a[*]}"
  $r "${a[@]}" >> $LOG 2>&1 || fail "step $lab (rc $?)"
  if [ "$lab" = selfcheck ]; then          # the acceptance record of the pair (first batch of this split), its own log line
    nrec=0; for f in $RUND/eval_extra/selfcheck_*.json; do [ -s "$f" ] || continue; nrec=$((nrec + 1))
      say "acceptance record $f sha256 $(sha256sum $f | cut -d' ' -f1)"; done
    [ $nrec -ge 1 ] || fail "selfcheck left no acceptance record in $RUND/eval_extra"
  fi
done
release
say "generation done after $(( $(date +%s) - T0 )) s"
for o in ${F[OUT_x]} "${OUTS[@]}"; do [ -s "$o" ] || fail "expected output $o missing"; done
"${ADOPT[@]}" >> $LOG 2>&1 || fail "adopt (rc $?; see the log)"
say "adopted (replay: verified only): ${REQ[*]}"
touch $LOGD/FINAL_${TAG}_DONE
