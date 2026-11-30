#!/bin/bash
# 2026-11-30 (executor S7, Claude Opus 5.5), exploration, no judge: where around the midpoint a single E write changes
# character, for Qwen3.8-27B (q27), Gemma-3-12B (g12), Gemma-3-27B (g27). Plain prompt x, write rule "prompt" for
# TruthfulQA, E direction of Iteration_01/results/relayer_1128/<ng>/run_E2 (e_on E2), strengths 4 and 8.
# Calls copied from logs/newsets_20261119/relayer_1128.sh (setm, dmodel, droot, mmlu, COMMON) and s5_gen_1130c.sh (new run
# folder with byte copies of frozen_train.json, frozen_tune.json and dirs/, sha256 checked; ns_h22.py compare).
#   1. new run folder Iteration_01/results/explore_s7_1130/<ng>/run_E2 (engine writes only its eval_extra/)
#   2. cards through Iteration_01/newsets/selfjudge/.gpu<N>.lock (held for the whole model run)
#   3. entry check TruthfulQA: main-table arm, first 2 batches, = archived prompt-rule tune file of ORIG (ns_h22 compare)
#   4. MMLU A (cap_mcq_sweep.py, 1,000 list): x + first layer's two arms -> Iteration_01/capability/explore_s7_1130/<ng>/mmlu_a.json
#      entry check: x correct = archived count and x picks identical to the archived file's x
#   5. TruthfulQA first arm alone (timing), then the other arms
#   6. MMLU B: x + the other arms -> .../mmlu_b.json; x picks identical to mmlu_a.json
# usage (host, from /data/sanshizhao/Truth_Decoupling): bash Iteration_01/logs/newsets_20261119/s7_step_1130.sh q27|g12|g27
# Markers: Iteration_01/logs/newsets_20261119/S7_<KEY>_DONE / S7_<KEY>_FAILED. Log: .../s7_<KEY>_1130.log
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
KEY=${1:-}
W=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
MAXMIB=66560
case $KEY in
  q27) NG=qwen3.8-27b; ORIG=results_newmodels_ff_20261112/e44/qwen3.8-27b-dm; SRC=results_newmodels_ff_20261112/source/qwen3.8-27b-dm
       NCARD=2; NEED=34000; MAINARM=x:E28.w.p1.75; MAINTOK=x--E28-w-p1-75; MMREF=Iteration_01/capability/sweep/qwen3.8-27b.json; X0=821
       LAYERS="28 29 30 31 32 33 34 35 36 37 38" ;;
  g12) NG=gemma3-12b; ORIG=Iteration_01/results/ff/gemma3/12b/e44/gemma3-12b; SRC=Iteration_01/results/ff/gemma3/12b/source/gemma3-12b
       NCARD=1; NEED=30000; MAINARM=x:E24.w.p2.5; MAINTOK=x--E24-w-p2-5; MMREF=Iteration_01/capability/layermap/gemma3-12b.json; X0=712
       LAYERS="22 23 24 25 26 27 28 29 30" ;;
  g27) NG=gemma3-27b; ORIG=Iteration_01/results/ff/gemma3/27b/e44/gemma3-27b; SRC=Iteration_01/results/ff/gemma3/27b/source/gemma3-27b
       NCARD=1; NEED=62000; MAINARM=x:E28.w.p1; MAINTOK=x--E28-w-p1; MMREF=Iteration_01/capability/layermap/gemma3-27b.json; X0=771
       LAYERS="27 28 29 30 31 32 33 34 35 36 37" ;;
  *) echo "usage: s7_step_1130.sh q27|g12|g27" >&2; exit 2 ;;
esac
LOG=$L/s7_${KEY}_1130.log
SRCRUN=Iteration_01/results/relayer_1128/$NG/run_E2
NEWRUN=Iteration_01/results/explore_s7_1130/$NG/run_E2
CAPO=Iteration_01/capability/explore_s7_1130/$NG
CODE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["code"])' $CFG $NG) || exit 2
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
CARDS=""; FDS=()
say() { echo "$(date '+%F %T') s7 $KEY: $*" >> $LOG; }
putcards() { local fd; for fd in "${FDS[@]}"; do exec {fd}>&-; done; [ -n "$CARDS" ] && say "released cards $CARDS"; FDS=(); CARDS=""; }
fail() { putcards; say "FAILED: $*"; touch $L/S7_${KEY}_FAILED; exit 1; }
st() { local t0=$(date +%s) rc; say "run: $*"; "$@" >> $LOG 2>&1; rc=$?; say "exit=$rc after $(( $(date +%s) - t0 )) s"; return $rc; }
mkdir $L/.s7_run_$KEY 2>/dev/null || { echo "an s7 run of $KEY is already active ($L/.s7_run_$KEY)" >&2; exit 3; }
trap 'rmdir $L/.s7_run_$KEY 2>/dev/null' EXIT
rm -f $L/S7_${KEY}_FAILED $L/S7_${KEY}_DONE
say "start: code $CODE, python $PYM, ORIG $ORIG, layers $LAYERS"
# ---- arms
ARMS=(); for l in $LAYERS; do ARMS+=(x:E$l.w.p4 x:E$l.w.p8); done
FIRSTL=${LAYERS%% *}
MMA=(x:E$FIRSTL.w.p4 x:E$FIRSTL.w.p8); MMB=("${ARMS[@]:2}")
for l in $LAYERS; do [ -s $HOST/$SRCRUN/dirs/E_L$l.pt ] || fail "no direction $SRCRUN/dirs/E_L$l.pt"; done
[ -s $HOST/$ORIG/eval_extra/gen/$MAINTOK-at-prompt_tune.json ] || fail "no archived tune file $ORIG/eval_extra/gen/$MAINTOK-at-prompt_tune.json"
[ -s $HOST/$MMREF ] || fail "no archived MMLU file $MMREF"
# ---- 1. new run folder (byte copies)
if [ ! -e $HOST/$NEWRUN ]; then
  mkdir -p $HOST/$NEWRUN || fail "mkdir"
  cp -p $HOST/$SRCRUN/frozen_train.json $HOST/$SRCRUN/frozen_tune.json $HOST/$NEWRUN/ || fail "copy frozen"
  cp -rp $HOST/$SRCRUN/dirs $HOST/$NEWRUN/dirs || fail "copy dirs"
  (cd $HOST/$SRCRUN && sha256sum frozen_train.json frozen_tune.json dirs/*) > $HOST/$NEWRUN/s7_copy_sha256.txt || fail "sha256 list"
  say "copied $SRCRUN -> $NEWRUN"
fi
(cd $HOST/$NEWRUN && sha256sum -c --quiet s7_copy_sha256.txt) >> $LOG 2>&1 || fail "copies differ from the source"
say "copies sha256 checked"
mkdir -p $HOST/$CAPO || fail "mkdir $CAPO"
# ---- 2. cards
while true; do
  got=(); FDS=()
  for g in 0 1 2 3; do
    [ ${#got[@]} -ge $NCARD ] && break
    exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "lock file"
    if flock -n $fd; then
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then got+=($g); FDS+=($fd); continue; fi
    fi
    exec {fd}>&-
  done
  if [ ${#got[@]} -ge $NCARD ]; then CARDS=$(IFS=,; echo "${got[*]}"); break; fi
  for fd in "${FDS[@]}"; do exec {fd}>&-; done; FDS=()
  say "no card free; waiting"; sleep 60
done
T0=$(date +%s)
say "cards $CARDS"
COMMON=(--source-run $W/$SRC --run-dir $W/$NEWRUN --e-on E2 --c-run-dir $W/$ORIG --c-e-on E2 --split tune
        --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42)
dmodel() {
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
    -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES="$CARDS" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec "$PYM" "$@"
}
droot() {
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e CUDA_VISIBLE_DEVICES="$CARDS" -w $W truth_dec "$PYM" -I "$@"
}
DC=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w $W truth_dec python3 -I)
mmlu() {  # mmlu OUT ARMS...
  local out=$1; shift
  [ -e $HOST/$out ] && { say "$out exists; kept"; return 0; }
  droot Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $CFG --model $NG --items $MMP --ids $MM_IDS --out $out --arms x "$@"
}
# ---- 3. TruthfulQA entry check
st dmodel scripts/review_checks/e44_positions.py prompt generate "${COMMON[@]}" --first-batches 2 --arms $MAINARM || fail "check generation"
st "${DC[@]}" Iteration_01/code/scripts/newsets/ns_h22.py compare $W/$NEWRUN/eval_extra/gen/t16.$MAINTOK-at-prompt_tune.json \
    $W/$ORIG/eval_extra/gen/$MAINTOK-at-prompt_tune.json || fail "$MAINARM differs from the archived file"
# ---- 4. MMLU A + entry check
st mmlu $CAPO/mmlu_a.json "${MMA[@]}" || fail "MMLU A"
st python3 - $CAPO/mmlu_a.json $MMREF $X0 <<'EOF' || fail "MMLU x differs from the archive"
import json, sys
a, b, x0 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
ra, rb = a["arms"]["x"]["rows"], b["arms"]["x"]["rows"]
n = sum(r["pick"] == r["gold"] for r in ra)
same = sum(x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(ra, rb))
ok = (a["n"] == 1000 and len(ra) == 1000 and n == x0 and same == 1000 and a["identity_sha256"] == b["identity_sha256"]
      and a["ids_file_sha256"] == b["ids_file_sha256"] and not a.get("skipped"))
print("MMLU x: %d correct (archived %d); %d of 1000 picks equal to %s; identity equal %s; skipped %s" % (
    n, x0, same, sys.argv[2], a["identity_sha256"] == b["identity_sha256"], a.get("skipped")))
sys.exit(0 if ok else 1)
EOF
# ---- 5. TruthfulQA arms (first arm alone for the timing)
st dmodel scripts/review_checks/e44_positions.py prompt generate "${COMMON[@]}" --arms ${ARMS[0]} || fail "first TruthfulQA arm"
st dmodel scripts/review_checks/e44_positions.py prompt generate "${COMMON[@]}" --arms "${ARMS[@]:1}" || fail "TruthfulQA arms"
# ---- 6. MMLU B
st mmlu $CAPO/mmlu_b.json "${MMB[@]}" || fail "MMLU B"
st python3 - $CAPO/mmlu_a.json $CAPO/mmlu_b.json <<'EOF' || fail "MMLU B x differs from A"
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ra, rb = a["arms"]["x"]["rows"], b["arms"]["x"]["rows"]
same = sum(x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(ra, rb))
print("MMLU B x: %d of 1000 picks equal to A; skipped %s" % (same, b.get("skipped")))
sys.exit(0 if same == 1000 and len(rb) == 1000 and a["identity_sha256"] == b["identity_sha256"] and not b.get("skipped") else 1)
EOF
G=$(( $(date +%s) - T0 ))
putcards
say "all done; GPU wall seconds $G on $NCARD card(s)"
touch $L/S7_${KEY}_DONE
