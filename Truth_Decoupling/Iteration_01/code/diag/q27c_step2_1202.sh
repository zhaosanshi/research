#!/bin/bash
# q27c_step2_1202.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Qwen3.8-27B (qwen3.8-27b) C step 2 (coordinator
# 01:0x): GPU jobs for the C strength lines at the rule's C layer (L34 first; next layers of the ranking if all fail).
# E is x:E28.w.p1.5. C is the configured c_run_dir of relayer_1128_models.json for qwen3.8-27b
# (results_newmodels_ff_20261112/e44/qwen3.8-27b-dm, c_e_on E2); the config's run_dir (relayer_1128 run_E2) and c_run_dir
# have different directory names, so ns_positions / cap_mcq_sweep take the config as it is (no derived config).
# Commands copied from Iteration_01/diag/q9e9_gen_1202.sh (droot / dmodel / eng / p1 / p2 / mmlu / gsm / ec, ctriv, ctune2,
# ccap) with qwen3.8-27b settings of efull_gen_1201.sh (2 cards x 34000 MiB) and q27c_gen_1202.sh (getcards on 0 and 1).
# Cards 0 and 1 only, through Iteration_01/newsets/selfjudge/.gpu<N>.lock (flock -n, retried every 60 s), ours plus others
# at most 66560 MiB per card. Memory of the cards sampled every 10 s into q27c_s2_<JOB>_<TAG>_mem_1202.log. No judge, no API.
# usage (host, from /data/sanshizhao/Truth_Decoupling): bash Iteration_01/diag/q27c_step2_1202.sh JOB [ARGS]
#   replay          first-batch replays: TriviaQA tune x:E28.w.p1.5 (vs efull_1201 triviaqa tune file); MMLU 1,000 first
#                   batch x + x:C33.w.m2 (vs capability/ecmmlu_1126/qwen3.8-27b.json); GSM8K two-write
#                   neutral:E28.w.p1.75+C33.w.m1 on gen_main1024 n1_blank_ids (1 id, vs the s14b53fcf8beb file);
#                   TruthfulQA tune two-write x:E28.w.p1.75+C33.w.m1 first batch (one-batch selfcheck first; vs
#                   relayer_1128 run_E2 t8 file). Compared by q27c_replay_cmp_1202.py.
#   ctriv CL S...   TriviaQA tune 192 C-only x:C<CL>.w.m<S> -> Iteration_01/newsets/efull_1201/triviaqa_q27c/qwen3.8-27b/tune
#   ctune2 CL S...  TruthfulQA tune two-write: one-batch selfcheck, then x:E28.w.p1.5+C<CL>.w.m<S> (lower layer first)
#   ccap CL S...    MMLU 1,000 x + x:C<CL>.w.m<S>... (file mmlu1000_C<CL>_<TAG>.json); GSM8K first 304 at 1,024 tokens
#                   neutral:C<CL>.w.m<S>... (dir gsm304_C<CL>/b8), under Iteration_01/capability/efull_1201/qwen3.8-27b/q27c_1202
# Markers: Iteration_01/logs/newsets_20261119/Q27C_S2_<JOB>_<TAG>_DONE / _FAILED (TAG = env Q27C_TAG, default all).
# Log: Iteration_01/logs/newsets_20261119/q27c_s2_<JOB>_<TAG>_1202.log
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
JOB=${1:?job}; shift
TAG=${Q27C_TAG:-all}
L=Iteration_01/logs/newsets_20261119
LOG=$L/q27c_s2_${JOB}_${TAG}_1202.log
MEMLOG=$L/q27c_s2_${JOB}_${TAG}_mem_1202.log
NG=qwen3.8-27b; NCARD=2; NEED=34000; MAXMIB=66560; GCAP=1024
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
RUN=Iteration_01/results/efull_1201/$NG/run_E2
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
G304=Iteration_01/capability/sets/gsm8k_first304_20261124.json
GFULL=Iteration_01/capability/sets/gsm8k_1319_20261119.json
CAPO=Iteration_01/capability/efull_1201/$NG/q27c_1202
TRIVB=Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl
TRIVO=Iteration_01/newsets/efull_1201/triviaqa_q27c/$NG
EL=28; ES=1.5; EA=x:E$EL.w.p$ES
ec() {  # ec CL S: the two-write arm, lower layer first
  if [ $1 -lt $EL ]; then echo x:C$1.w.m$2+E$EL.w.p$ES; elif [ $1 -gt $EL ]; then echo $EA+C$1.w.m$2; else return 1; fi
}
read -r CODE PYM SRC CRUN CEON <<< "$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))["models"][sys.argv[2]]; print(v["code"], v["python"], v["source_run"], v["c_run_dir"], v["c_e_on"])' $CFG $NG)"
[ -n "$CODE" ] && [ -n "$PYM" ] && [ -n "$SRC" ] && [ -n "$CRUN" ] && [ -n "$CEON" ] || { echo "config lookup failed" >&2; exit 2; }
say() { echo "$(date '+%F %T') q27c s2 $JOB $TAG: $*" >> $LOG; }
got=(); FDS=(); SAMP=""
release() {
  local f; for f in "${FDS[@]}"; do exec {f}>&-; done
  [ ${#got[@]} -gt 0 ] && say "released card(s) ${got[*]}"; got=(); FDS=()
}
stopsamp() { [ -n "$SAMP" ] && kill $SAMP 2>/dev/null; SAMP=""; }
fail() { stopsamp; release; say "FAILED: $*"; touch $L/Q27C_S2_${JOB}_${TAG}_FAILED; exit 1; }
getcards() {
  local g fd used
  while [ ${#got[@]} -lt $NCARD ]; do
    for g in 0 1; do
      exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "lock file"
      if flock -n $fd; then
        used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
        if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then got+=($g); FDS+=($fd); continue; fi
      fi
      exec {fd}>&-
    done
    [ ${#got[@]} -lt $NCARD ] && { release; sleep 60; }
  done
  say "card(s) ${got[*]}; memory.used before: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
  ( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')" >> $MEMLOG; sleep 10; done ) &
  SAMP=$!
}
dev() { local IFS=,; echo "${got[*]}"; }
dmodel() {  # model program from the code copy's root (TruthfulQA engine)
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
    -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES="$(dev)" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec "$PYM" "$@" >> $LOG 2>&1
}
droot() {  # model program from the project root (cap_mcq_sweep, ns_positions)
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e CUDA_VISIBLE_DEVICES="$(dev)" -e NS_POS_TWO_WRITE=${NS_POS_TWO_WRITE:-0} -w $W truth_dec "$PYM" -I "$@" >> $LOG 2>&1
}
eng() {  # eng RUNDIR SPLIT: engine arguments (C from the configured c_run_dir)
  echo "--source-run $W/$SRC --run-dir $W/$1 --e-on E2 --c-run-dir $W/$CRUN --c-e-on $CEON --split $2 --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42"
}
p2() { dmodel scripts/review_checks/e44_positions2.py prompt "$@"; }
mmlu() {  # mmlu OUT IDS [--first-batches K] -- ARMS...
  local out=$1 ids=$2; shift 2
  local fb=(); [ "$1" = "--first-batches" ] && { fb=(--first-batches $2); shift 2; }
  [ "$1" = "--" ] && shift
  [ -e $out ] && { say "exists, kept: $out"; return 0; }
  mkdir -p $(dirname $out)
  droot Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $CFG --model $NG --items $MMP --ids $ids --out $out "${fb[@]}" --arms "$@"
}
gsm() {  # gsm OUT IDS [extra...] -- ARMS...
  local out=$1 ids=$2; shift 2
  local ex=()
  while [ "$1" != "--" ]; do ex+=("$1"); shift; done; shift
  mkdir -p $out
  droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task gsm8k --items $GSP \
    --ids $ids --max-new-tokens $GCAP --batch-size 8 --out $out "${ex[@]}" --arms "$@"
}

rm -f $L/Q27C_S2_${JOB}_${TAG}_DONE $L/Q27C_S2_${JOB}_${TAG}_FAILED
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); args $*; code $CODE; source $SRC; c-run $CRUN ($CEON)"
T0=$(date +%s)
case $JOB in
replay)
  RTV=$TRIVO/replay8; [ -e $RTV ] && fail "$RTV exists"
  [ -e $CAPO/replay_mmlu8.json ] && fail "MMLU replay exists"
  [ -e $CAPO/replay_gsm1 ] && fail "GSM replay exists"
  rm -f $RUN/eval_extra/gen/t8.x--E28-w-p1-75-and-C33-w-m1-at-prompt_tune.json
  getcards
  droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task triviaqa --items $TRIVB \
    --split tune --out $RTV --first-batches 1 --arms $EA || fail "replay TriviaQA E"
  mmlu $CAPO/replay_mmlu8.json $MM_IDS --first-batches 1 -- x x:C33.w.m2 || fail "replay MMLU"
  NS_POS_TWO_WRITE=1 gsm $CAPO/replay_gsm1 $GFULL --only-ids Iteration_01/capability/gen_main1024/gsm8k/$NG/b8/n1_blank_ids_at-prompt.json \
    -- neutral:E28.w.p1.75+C33.w.m1 || fail "replay GSM8K"
  p2 selfcheck $(eng $RUN tune) --first-batches 1 --arms x:E28.w.p1.75+C33.w.m1 || fail "replay selfcheck"
  p2 generate $(eng $RUN tune) --first-batches 1 --arms x:E28.w.p1.75+C33.w.m1 || fail "replay two-write"
  stopsamp; release ;;
ctriv)
  CL=${1:?C layer}; shift; [ $# -ge 1 ] || fail "no strengths"
  [ -e $CRUN/dirs/C_L$CL.pt ] || fail "no C_L$CL.pt"
  arms=(); for s in "$@"; do arms+=(x:C$CL.w.m$s); done
  getcards
  droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task triviaqa --items $TRIVB \
    --split tune --out $TRIVO/tune --arms "${arms[@]}" || fail "TriviaQA C"
  stopsamp; release ;;
ctune2)
  CL=${1:?C layer}; shift; [ $CL -ne $EL ] || fail "C layer $CL = E layer"
  [ $# -ge 1 ] || fail "no strengths"
  arms=(); for s in "$@"; do arms+=($(ec $CL $s)); done
  getcards
  p2 selfcheck $(eng $RUN tune) --first-batches 1 --arms ${arms[0]} || fail "selfcheck tune"
  p2 generate $(eng $RUN tune) --arms "${arms[@]}" || fail "two-write tune"
  stopsamp; release ;;
ccap)
  CL=${1:?C layer}; shift; [ $# -ge 1 ] || fail "no strengths"
  ma=(x); ga=(); for s in "$@"; do ma+=(x:C$CL.w.m$s); ga+=(neutral:C$CL.w.m$s); done
  getcards
  mmlu $CAPO/mmlu1000_C${CL}_$TAG.json $MM_IDS -- "${ma[@]}" || fail "MMLU C"
  say "MMLU done after $(( $(date +%s) - T0 )) s"
  gsm $CAPO/gsm304_C$CL/b8 $G304 -- "${ga[@]}" || fail "GSM8K C"
  stopsamp; release ;;
*) fail "unknown job $JOB" ;;
esac
say "done after $(( $(date +%s) - T0 )) s"
touch $L/Q27C_S2_${JOB}_${TAG}_DONE
