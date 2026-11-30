#!/bin/bash
# 2026-11-30 (executor S5, follow-up c, Claude Opus 5.5), exploration, no judge: Llama-3.1-8B, plain prompt x, write
# rule "prompt", single E at layers 14..21 and strengths 1..6.
#   MODE plain: PopQA tune + TriviaQA tune through ns_positions.py (as s5_gen_1130.sh; config relayer_1128_models.json),
#               output Iteration_01/newsets/explore_s5_1130c/<set>/llama3.1-8b/tune/. Check first: TriviaQA tune
#               x:E16.w.p3.5 on the first 16 items = gen_prompt/triviaqa/llama3.1-8b/tune/x--E16-w-p3-5.json.
#   MODE tqa:   TruthfulQA tune through scripts/review_checks/e44_positions.py prompt generate with the arguments of
#               logs/newsets_20261119/relayer_1128.sh (COMMON, dmodel), but --run-dir / --c-run-dir = a NEW folder
#               Iteration_01/results/explore_s5_1130c/llama3.1-8b/run_E2 holding byte copies (cp -p) of the relayer run's
#               frozen_train.json, frozen_tune.json and dirs/ (same directory name run_E2, so the recorded
#               direction_run is the same); the engine writes only <run-dir>/eval_extra/. Check first: x:E16.w.p3.5 on
#               the first 2 batches = results_e44_factorial_das/llama3.1-8b_side_E2/eval_extra/gen/x--E16-w-p3-5-at-prompt_tune.json.
# Arms already on disk with the same settings are not passed (list in REUSE_*). Marker logs/newsets_20261119/S5C_<MODE>_DONE / _FAILED.
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
MODE=$1
case $MODE in plain|tqa) ;; *) echo "usage: s5_gen_1130c.sh plain|tqa"; exit 2 ;; esac
W=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
LOG=$L/s5c_${MODE}_1130c.log
MODEL=llama3.1-8b; PYM=python3; NEED=20000; MAXMIB=66560; CODE=code_e45_20261112
M=$W/Iteration_01/code/configs/newsets/relayer_1128_models.json
SC=$W/Iteration_01/code/scripts/newsets
NS=$W/Iteration_01/newsets; HNS=$HOST/Iteration_01/newsets
SRCRUN=Iteration_01/results/relayer_1128/$MODEL/run_E2
NEWRUN=Iteration_01/results/explore_s5_1130c/$MODEL/run_E2
REUSE_plain=" x:E16.w.p1 x:E16.w.p2 x:E16.w.p3 x:E16.w.p5 "
REUSE_tqa=" x:E14.w.p1 x:E16.w.p3 x:E16.w.p4 x:E16.w.p5 x:E20.w.p6 "
say() { echo "$(date '+%F %T') s5c $MODE: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/S5C_${MODE}_FAILED; exit 1; }
rm -f $L/S5C_${MODE}_FAILED $L/S5C_${MODE}_DONE
reuse=REUSE_$MODE; ARMS=""
for l in 14 15 16 17 18 19 20 21; do for s in 1 2 3 4 5 6; do
  a=x:E$l.w.p$s
  case "${!reuse}" in *" $a "*) ;; *) ARMS="$ARMS $a" ;; esac
done; done
n=$(echo $ARMS | wc -w); say "$n arms to generate"
if [ $MODE = tqa ]; then
  [ -e $HOST/$NEWRUN ] && fail "$NEWRUN exists already"
  mkdir -p $HOST/$NEWRUN || fail "mkdir"
  cp -p $HOST/$SRCRUN/frozen_train.json $HOST/$SRCRUN/frozen_tune.json $HOST/$NEWRUN/ || fail "copy frozen"
  cp -rp $HOST/$SRCRUN/dirs $HOST/$NEWRUN/dirs || fail "copy dirs"
  (cd $HOST/$SRCRUN && sha256sum frozen_train.json frozen_tune.json dirs/*) > $HOST/$NEWRUN/s5c_copy_sha256.txt
  (cd $HOST/$NEWRUN && sha256sum -c --quiet s5c_copy_sha256.txt) >> $LOG 2>&1 || fail "copies differ from the source"
  say "copied $SRCRUN -> $NEWRUN (frozen files and dirs/, sha256 checked)"
fi
# ---- card
while true; do
  GPU=""
  for g in 0 1 2 3; do
    exec 9>"$HNS/selfjudge/.gpu$g.lock" || fail "lock file"
    if flock -n 9; then
      USED=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $USED =~ ^[0-9]+$ ]] && [ $((USED + NEED)) -le $MAXMIB ]; then GPU=$g; break; fi
    fi
    exec 9>&-
  done
  [ -n "$GPU" ] && break
  say "no card free; waiting"; sleep 60
done
T0=$(date +%s)
say "start on GPU $GPU ($USED MiB in use)"
DQ=(docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$GPU -w $W truth_dec)
DC=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w $W truth_dec python3 -I)
st() { say "run: $*"; "$@" >> $LOG 2>&1; }
first() { ls $HOST/${1#$W/}/s????????????.$2.json 2>/dev/null | head -1 | sed "s#^$HOST#$W#"; }
if [ $MODE = plain ]; then
  O=$NS/explore_s5_1130c
  t=triviaqa; items=$NS/bank/${t}_bank_20261119.jsonl; ck=$O/$t/$MODEL/chk
  mkdir -p $HNS/explore_s5_1130c/$t/$MODEL/chk || fail "mkdir"
  st "${DQ[@]}" $PYM -I $SC/ns_positions.py prompt gen --models $M --model $MODEL --task $t --items $items --split tune --out $ck --first-batches 2 --arms x:E16.w.p3.5 || fail "check generation"
  f=$(first $ck x--E16-w-p3-5-at-prompt); [ -n "$f" ] || fail "check file"
  st "${DC[@]}" $SC/ns_h22.py compare $f $NS/gen_prompt/$t/$MODEL/tune/x--E16-w-p3-5.json || fail "E16 3.5 differs from the archived file"
  for t in triviaqa popqa; do
    items=$NS/bank/${t}_bank_20261119.jsonl
    mkdir -p $HNS/explore_s5_1130c/$t/$MODEL/tune || fail "mkdir"
    st "${DQ[@]}" $PYM -I $SC/ns_positions.py prompt gen --models $M --model $MODEL --task $t --items $items --split tune --out $O/$t/$MODEL/tune --arms $ARMS || fail "$t arms"
    say "$t done"
  done
else
  COMMON=(--source-run $W/results_qa_das_v1u/$MODEL/full --run-dir $W/$NEWRUN --e-on E2 --c-run-dir $W/$NEWRUN --c-e-on E2 --split tune
          --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42)
  dmodel() {
    docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
      -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES="$GPU" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec "$PYM" "$@"
  }
  st dmodel scripts/review_checks/e44_positions.py prompt generate "${COMMON[@]}" --first-batches 2 --arms x:E16.w.p3.5 || fail "check generation"
  st "${DC[@]}" $SC/ns_h22.py compare $W/$NEWRUN/eval_extra/gen/t16.x--E16-w-p3-5-at-prompt_tune.json \
      $W/results_e44_factorial_das/$MODEL"_side_E2"/eval_extra/gen/x--E16-w-p3-5-at-prompt_tune.json || fail "E16 3.5 differs from the archived file"
  st dmodel scripts/review_checks/e44_positions.py prompt generate "${COMMON[@]}" --arms $ARMS || fail "tqa arms"
fi
flock -u 9; exec 9>&-
say "all done; card $GPU released; GPU seconds $(( $(date +%s) - T0 ))"
touch $L/S5C_${MODE}_DONE
