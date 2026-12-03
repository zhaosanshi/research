#!/bin/bash
# sel_run.sh -- sel1203 part B1 (executor B1, Claude Opus 5.5, 2026-12-03 Beijing). ONE launcher for all five models:
# answers on the GPUs for the E / C selection rule (Iteration_01/discussion/selection_rule/2026-12-03_e_c_selection_rule.md).
# No judge, no API. Every per-model value comes from Iteration_01/code/configs/newsets/sel1203_models.json (read through
# sel_adopt.py shellvars); the engine's model config is derived from it (sel_adopt.py engine-config).
# Card locks, memory caps, docker call and markers follow Iteration_01/logs/newsets_20261119/efull_check_1202.sh:
# lock files Iteration_01/newsets/selfjudge/.gpu<N>.lock (flock -n, retried every 60 s), cards 0 1 2 only, ours plus
# others at most 66,560 MiB per card, cards and MiB per card from the config, CARDS (env) restricts the cards.
#
# usage (host, from /data/sanshizhao/Truth_Decoupling):
#   [DRYRUN=1] [CARDS="0 1 2"] [SEL_TAG=t] bash Iteration_01/code/select/sel_run.sh MODEL DIR JOB [CELL...]
#   DIR   E | C | x        (x = no write; only for JOB triv, without cells)
#   CELL  LAYER:STRENGTH   e.g. 17:2  12:0.25  (checked against the rule grid by sel_adopt.py cellcheck)
#   JOB   tune      TruthfulQA tune answers (e44_positions.py prompt generate, plain prompt x, only this direction
#                   written) in the run dir results/sel_1203/raw/MODEL/tune_run (byte copies of the frozen files and
#                   E directions of the model's e_run_dir; C read from c_run_dir)
#         mmlu7021  MMLU 7,021 selection half, arms x + the cells (cap_mcq_sweep.py, as efull_check_1202.sh)
#                   -> raw/MODEL/mmlu7021/<DIR>_<sha12 of the arm list>.json
#         gsm1319   GSM8K 1,319 at the model's new-token limit, in SEGMENTS of the fixed id order [0,304) [304,560)
#                   [560,816) [816,1072) [1072,1319) (config segment_ends) -> raw/MODEL/gsm1319/s<digest>.<arm>.json.
#                   Every segment starts at a multiple of the batch size 8, so every batch holds the same 8 items as a
#                   one-call run: the segment ends change only the time, never an answer. After each segment
#                   sel_gsm_seg.py scores the done prefix per cell and asks sel_rule.certain_fail_count; a cell that has
#                   certainly failed gets a "stopped" record and no further segments. The cards are held throughout.
#         triv      TriviaQA 1,000 = tune 192 (bank 20261119) + sel808 (bank sel808), plain prompt x, through
#                   Iteration_01/diag/trivsel_nsgen_1203.py (prompt gen for E / C, plain gen for x)
#                   -> raw/MODEL/triv/tune/ and raw/MODEL/triv/sel808/. SEL_TRIV_SPLITS (env) restricts the splits.
#   After a job (not in replay mode) the new answers are adopted into records: sel_adopt.py adopt MODEL --kinds K.
# Environment:
#   DRYRUN=1        print every command that would run and exit 0 (no files written, no lock taken, no GPU touched)
#   SEL_REPLAY=1    replay mode: outputs under results/sel_1203/replay/MODEL/ (never raw/), first batch only (8
#                   questions) for tune / triv / mmlu; gsm1319 runs ONE segment given by SEL_GSM_RANGE="A B" through the
#                   same segment code; no scoring, no records (compare with sel_adopt.py compare)
#   SEL_RESUME=1    gsm1319 only: segment files already present are accepted (the engine re-checks their contract and
#                   skips them); without it an existing output file stops the run
# Markers: Iteration_01/results/sel_1203/logs/SEL_<TAG>_DONE / _FAILED; log sel_<TAG>.log (same dir).
# TAG = SEL_TAG or MODEL_DIR_JOB_<sha8 of the cells>[_replay].
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
NG=${1:?model}; DIR=${2:?direction E C or x}; JOB=${3:?job}; shift 3
CELLS=("$@")
SEL=Iteration_01/code/select
OUTR=Iteration_01/results/sel_1203
DCFG=$OUTR/derived/sel1203_engine_models.json
DRY=${DRYRUN:-0}; REPLAY=${SEL_REPLAY:-0}; RESUME=${SEL_RESUME:-0}
die() { echo "sel_run: $*" >&2; exit 2; }
case $DIR in E|C) [ ${#CELLS[@]} -ge 1 ] || die "no cells" ;; x) [ $JOB = triv ] && [ ${#CELLS[@]} -eq 0 ] || die "DIR x: only JOB triv, no cells (the other baselines are the archived files of the config)" ;; *) die "DIR $DIR" ;; esac
case $JOB in tune|mmlu7021|gsm1319|triv) ;; *) die "job $JOB" ;; esac
[ "$RESUME" = 0 ] || [ $JOB = gsm1319 ] || die "SEL_RESUME only for gsm1319"

# ---- config values (sel_adopt.py shellvars checks every value for plain path characters; no eval)
declare -A V
while IFS= read -r line; do V[${line%%=*}]=${line#*=}; done < <(python3 -I -B $SEL/sel_adopt.py shellvars $NG) || die "shellvars"
[ -n "${V[PY]:-}" ] && [ -n "${V[NCARD]:-}" ] && [ -n "${V[NEED]:-}" ] || die "config lookup failed for $NG"
NCARD=${V[NCARD]}; NEED=${V[NEED]}; MAXMIB=${V[MAXMIB]}; PY=${V[PY]}; B=${V[BATCH]}

# ---- cells -> arms (the rule grid decides; the strength is written as the engine spells it)
IDS=(); STRS=(); LAYS=()
for c in "${CELLS[@]}"; do
  [[ $c =~ ^[0-9]+:[0-9.]+$ ]] || die "cell $c is not L:S"
  out=$(python3 -I -B $SEL/sel_adopt.py cellcheck $NG $DIR ${c%%:*} ${c#*:}) || die "cell $c rejected"
  IDS+=(${out%% *}); STRS+=(${out#* }); LAYS+=(${c%%:*})
done
SIGN=p; [ $DIR = C ] && SIGN=m
arm() { echo "$1:$DIR$2.w.$SIGN$3"; }          # arm BASE LAYER STRENGTH
tok() { echo "$1" | sed 's/:/--/; s/\./-/g'; } # newsets_gen.arm_token for single-write arms

if [ "$REPLAY" = 1 ]; then RAWM=$OUTR/replay/$NG; FB=(--first-batches 1); else RAWM=$OUTR/raw/$NG; FB=(); fi
CSHA=$(printf '%s\n' "${IDS[@]:-x}" | sha256sum | cut -c1-8)
TAG=${SEL_TAG:-${NG}_${DIR}_${JOB}_${CSHA}}; [ "$REPLAY" = 1 ] && [ -z "${SEL_TAG:-}" ] && TAG=${TAG}_replay
[[ $TAG =~ ^[A-Za-z0-9_.-]+$ ]] || die "tag $TAG"
LOGD=$OUTR/logs; LOG=$LOGD/sel_$TAG.log
CARDS=${CARDS:-${V[CARDS_ALLOWED]}}
for g in $CARDS; do [[ " ${V[CARDS_ALLOWED]} " == *" $g "* ]] || die "card $g not allowed"; done

# ---- docker command prefixes (efull_check_1202.sh D; efull_gen_1201.sh ds for the TruthfulQA engine)
DX=(docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
DCPU=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -w $W truth_dec python3 -I -B)
run_root() { "${DX[@]}" -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec "$PY" -I "$@"; }
run_code() { "${DX[@]}" -e CUDA_VISIBLE_DEVICES=$CARD -e TD_DATA_DIR=$W/code/data/processed -e PYTHONPATH=$W/${V[CODE]} \
  -w $W/${V[CODE]} truth_dec "$PY" "$@"; }

# ---- plan: commands per job (the same arrays are printed in DRYRUN and executed otherwise)
PLAN=()       # human-readable lines for DRYRUN / log
SETUP=()      # setup notes
case $JOB in
tune)
  RUND=$RAWM/tune_run
  ARMS=(); for k in "${!IDS[@]}"; do ARMS+=($(arm x ${LAYS[$k]} ${STRS[$k]})); done
  OUTS=(); for a in "${ARMS[@]}"; do
    if [ "$REPLAY" = 1 ]; then OUTS+=($RUND/eval_extra/gen/t$B.$(tok $a)-at-prompt_tune.json); else OUTS+=($RUND/eval_extra/gen/$(tok $a)-at-prompt_tune.json); fi
  done
  TUNE_ARGS=(scripts/review_checks/e44_positions.py prompt generate --source-run $W/${V[SRUN]} --run-dir $W/$RUND
    --e-on ${V[E_ON]} --c-run-dir $W/${V[C_RUN]} --c-e-on ${V[C_EON]} --split tune --batch-size $B
    --max-new-tokens ${V[TUNE_MAXNEW]} --max-target-tokens ${V[TUNE_MAXTGT]} --seed ${V[SEED]} "${FB[@]}" --arms "${ARMS[@]}")
  SETUP+=("copy (cp -p, then cmp) ${V[E_RUN]}/{frozen_train.json,frozen_tune.json} and dirs/E_L<l>.pt of the candidate layers -> $RUND")
  PLAN+=("run_code ${TUNE_ARGS[*]}") ;;
mmlu7021)
  ARMS=(x); for k in "${!IDS[@]}"; do ARMS+=($(arm x ${LAYS[$k]} ${STRS[$k]})); done
  ASHA=$(printf '%s\n' "${ARMS[@]}" | sha256sum | cut -c1-12)
  OUT1=$RAWM/mmlu7021/${DIR}_$ASHA.json; OUTS=($OUT1)
  MMLU_ARGS=(Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $DCFG --model $NG --items ${V[MMLU_ITEMS]}
    --ids ${V[MMLU_IDS]} --out $OUT1 "${FB[@]}" --arms "${ARMS[@]}")
  PLAN+=("run_root ${MMLU_ARGS[*]}") ;;
gsm1319)
  GOUT=$RAWM/gsm1319
  if [ "$REPLAY" = 1 ]; then
    [ -n "${SEL_GSM_RANGE:-}" ] || die "replay gsm1319 needs SEL_GSM_RANGE=\"A B\""
    read -r RA RB <<< "$SEL_GSM_RANGE"; SEGS=("$RA $RB")
  else
    [ -z "${SEL_GSM_RANGE:-}" ] || die "SEL_GSM_RANGE only in replay mode"
    read -r -a ENDS <<< "${V[SEG_ENDS]}"; SEGS=(); a=0; for z in "${ENDS[@]}"; do SEGS+=("$a $z"); a=$z; done
  fi
  ARMS=(); for k in "${!IDS[@]}"; do ARMS+=($(arm neutral ${LAYS[$k]} ${STRS[$k]})); done
  OUTS=()
  for sg in "${SEGS[@]}"; do
    read -r a z <<< "$sg"; SEGF=$OUTR/sets/gsm1319_${a}_${z}.json
    PLAN+=("segment $a..$z: run_root Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $DCFG --model $NG --task gsm8k --items ${V[GSM_ITEMS]} --ids ${V[GSM_IDS]} --only-ids $SEGF --max-new-tokens ${V[GCAP]} --batch-size $B --out $GOUT --arms <alive of: ${ARMS[*]}>")
    [ "$REPLAY" = 1 ] || PLAN+=("segment $a..$z: per alive cell: ${DCPU[*]} $SEL/sel_gsm_seg.py $NG $DIR L S  (exit 3 = certain failure -> cell stopped)")
  done
  for x in "${ARMS[@]}"; do OUTS+=($GOUT/s*.$(tok $x)-at-prompt.json); done   # any segment of the arm (glob)
  SETUP+=("segment id lists: python3 -I -B $SEL/sel_adopt.py gsmsegs $( [ "$REPLAY" = 1 ] && echo "--range $SEL_GSM_RANGE")") ;;
triv)
  SPLITS=${SEL_TRIV_SPLITS:-$( [ "$REPLAY" = 1 ] && echo tune || echo "tune sel808")}
  if [ $DIR = x ]; then ARMS=(x); MODE=plain; else ARMS=(); MODE=prompt; for k in "${!IDS[@]}"; do ARMS+=($(arm x ${LAYS[$k]} ${STRS[$k]})); done; fi
  OUTS=(); TRIV_CMDS=()
  for sp in $SPLITS; do
    case $sp in tune) BANK=${V[TRIV_TUNE_BANK]} ;; sel808) BANK=${V[TRIV_SEL_BANK]} ;; *) die "split $sp" ;; esac
    for a in "${ARMS[@]}"; do
      if [ $a = x ]; then n=x; else n=$(tok $a)-at-prompt; fi
      if [ "$REPLAY" = 1 ]; then OUTS+=($RAWM/triv/$sp/s*.$n.json); else OUTS+=($RAWM/triv/$sp/$n.json); fi
    done
    TRIV_CMDS+=("$MODE gen --models $DCFG --model $NG --task triviaqa --items $BANK --split $sp --max-new-tokens ${V[TRIV_MAXNEW]} --batch-size $B --out $RAWM/triv/$sp ${FB[*]} --arms ${ARMS[*]}")
    PLAN+=("run_root ${V[TRIV_ENTRY]} ${TRIV_CMDS[-1]}")
  done ;;
esac
[ "$REPLAY" = 1 ] || PLAN+=("adopt: ${DCPU[*]} $SEL/sel_adopt.py adopt $NG --kinds $(case $JOB in tune) echo tune_answers ;; triv) echo triv_answers ;; *) echo $JOB ;; esac)")

if [ "$DRY" = 1 ]; then
  echo "DRYRUN sel_run.sh $NG $DIR $JOB ${CELLS[*]:-}  tag $TAG  replay $REPLAY"
  echo "  cells: ${IDS[*]:-x}"
  echo "  cards: $NCARD x $NEED MiB from {$CARDS} (lock files ${V[LOCKDIR]}/.gpu<N>.lock, ours + others <= $MAXMIB MiB per card)"
  echo "  python in container: $PY; engine config (derived): $DCFG"
  for s in "${SETUP[@]}"; do echo "  setup: $s"; done
  echo "  docker prefix: ${DX[*]} -e CUDA_VISIBLE_DEVICES=<cards> -w $W truth_dec $PY -I ...  (run_code: -e TD_DATA_DIR=$W/code/data/processed -e PYTHONPATH=$W/${V[CODE]} -w $W/${V[CODE]}, no -I)"
  for p in "${PLAN[@]}"; do echo "  $p"; done
  for o in "${OUTS[@]}"; do echo "  output: $o$( [ -e "$o" ] && echo '   (EXISTS -> a real run would stop)')"; done
  echo "  markers: $LOGD/SEL_${TAG}_DONE / _FAILED; log $LOG"
  exit 0
fi

# ---- real run from here
mkdir -p $LOGD || die "mkdir $LOGD"
say() { echo "$(date '+%F %T') sel $TAG: $*" >> $LOG; }
got=(); FDS=(); CARD=""
release() { local f; for f in "${FDS[@]}"; do exec {f}>&-; done; [ ${#got[@]} -gt 0 ] && say "released card(s) ${got[*]}"; got=(); FDS=(); }
fail() { release; say "FAILED: $*"; touch $LOGD/SEL_${TAG}_FAILED; exit 1; }
mkdir $LOGD/.sel_$TAG 2>/dev/null || die "tag $TAG already active"
trap 'rmdir $LOGD/.sel_$TAG 2>/dev/null' EXIT
rm -f $LOGD/SEL_${TAG}_DONE $LOGD/SEL_${TAG}_FAILED
say "start $JOB $DIR cells [${IDS[*]:-x}] replay $REPLAY; launcher sha256 $(sha256sum $0 | cut -c1-16); config sha256 $(sha256sum Iteration_01/code/configs/newsets/sel1203_models.json | cut -c1-16)"
for o in "${OUTS[@]}"; do
  if [ -e "$o" ] && ! { [ $JOB = gsm1319 ] && [ "$RESUME" = 1 ]; }; then fail "$o exists (refusing to overwrite)"; fi
done

# setup (CPU)
python3 -I -B $SEL/sel_adopt.py engine-config >> $LOG 2>&1 || fail "engine-config"
case $JOB in
tune)
  mkdir -p $RUND/dirs || fail mkdir
  cpv() { [ -e $2 ] || cp -p $1 $2 || fail "copy $1"; cmp -s $1 $2 || fail "copy differs: $2"; }
  cpv ${V[E_RUN]}/frozen_train.json $RUND/frozen_train.json
  cpv ${V[E_RUN]}/frozen_tune.json $RUND/frozen_tune.json
  for l in $(python3 -I -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import sel_rule; print(" ".join(map(str, sel_rule.candidate_layers(int(sys.argv[2])))))' $SEL ${V[NL]}); do
    cpv ${V[E_RUN]}/dirs/E_L$l.pt $RUND/dirs/E_L$l.pt
  done ;;
gsm1319)
  if [ "$REPLAY" = 1 ]; then python3 -I -B $SEL/sel_adopt.py gsmsegs --range $RA $RB >> $LOG 2>&1 || fail gsmsegs
  else python3 -I -B $SEL/sel_adopt.py gsmsegs >> $LOG 2>&1 || fail gsmsegs; fi
  mkdir -p $GOUT || fail mkdir ;;
mmlu7021) mkdir -p $(dirname $OUT1) || fail mkdir ;;
triv) for sp in $SPLITS; do mkdir -p $RAWM/triv/$sp || fail mkdir; done ;;
esac

# cards (efull_check_1202.sh)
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
say "card(s) $CARD; memory.used before: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
T0=$(date +%s)
case $JOB in
tune) run_code "${TUNE_ARGS[@]}" >> $LOG 2>&1 || fail tune ;;
mmlu7021) run_root "${MMLU_ARGS[@]}" >> $LOG 2>&1 || fail mmlu ;;
triv) for cmdl in "${TRIV_CMDS[@]}"; do read -r -a ca <<< "$cmdl"; run_root ${V[TRIV_ENTRY]} "${ca[@]}" >> $LOG 2>&1 || fail "triv $cmdl"; done ;;
gsm1319)
  ALIVE=("${!ARMS[@]}")
  for sg in "${SEGS[@]}"; do
    read -r a z <<< "$sg"; SEGF=$OUTR/sets/gsm1319_${a}_${z}.json
    [ ${#ALIVE[@]} -gt 0 ] || break
    aa=(); for k in "${ALIVE[@]}"; do aa+=(${ARMS[$k]}); done
    say "segment $a..$z arms ${aa[*]}"
    run_root Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $DCFG --model $NG --task gsm8k \
      --items ${V[GSM_ITEMS]} --ids ${V[GSM_IDS]} --only-ids $SEGF --max-new-tokens ${V[GCAP]} --batch-size $B \
      --out $GOUT --arms "${aa[@]}" >> $LOG 2>&1 || fail "gsm segment $a..$z"
    [ "$REPLAY" = 1 ] && continue
    keep=()
    for k in "${ALIVE[@]}"; do
      "${DCPU[@]}" $SEL/sel_gsm_seg.py $NG $DIR ${LAYS[$k]} ${STRS[$k]} >> $LOG 2>&1; rc=$?
      case $rc in 0) keep+=($k) ;; 3) say "cell ${IDS[$k]} stopped after segment $a..$z (certain failure)" ;; *) fail "sel_gsm_seg ${IDS[$k]} rc $rc" ;; esac
    done
    ALIVE=("${keep[@]}")
  done ;;
esac
release
say "generation done after $(( $(date +%s) - T0 )) s"
if [ "$REPLAY" != 1 ]; then
  case $JOB in tune) K=tune_answers ;; triv) K=triv_answers ;; *) K=$JOB ;; esac
  "${DCPU[@]}" $SEL/sel_adopt.py adopt $NG --kinds $K >> $LOG 2>&1 || fail "adopt $K"
  say "adopted $K"
fi
touch $LOGD/SEL_${TAG}_DONE
