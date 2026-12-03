#!/bin/bash
# trivsel_gen_1203.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. TriviaQA generation for the 1,000-question
# ordinary line: the 808 new items (split sel808, bank triviaqa_bank_sel808_20261203.jsonl). Modelled on the ordinary part
# of Iteration_01/logs/newsets_20261119/efull_gen_1201.sh (same docker line, same cards x MiB per model, same lock loop,
# batch 8 and 48 new tokens = newsets_gen defaults, plain prompt "x"). Entry: Iteration_01/diag/trivsel_nsgen_1203.py
# (newsets_gen.py / ns_positions.py unchanged, main recompiled in memory to accept split sel808).
# Config per arm, as the 192-tune file of that arm was made:
#   no-write arm (x)                       code/configs/newsets/frozen_models_20261119.json  (newsets/gen/triviaqa/M/tune/x.json)
#   C arm of qwen3.5-9b                    logs/newsets_20261119/q9e9_models_crun_1202.json (retrained C, cnew_1202)
#   every other write arm (E; C of q27)    code/configs/newsets/relayer_1128_models.json   (efull_gen_1201.sh / q27c_step2)
# usage (host, project dir): [TRIVSEL_MODE=replay|smoke|full] [TRIVSEL_CARDS="0 1 2"] bash Iteration_01/diag/trivsel_gen_1203.sh MODEL TAG ARM...
#   replay  first batch (8 rows) of the TriviaQA TUNE split for each arm -> OUT/replay8, then trivsel_replay_cmp_1203.py
#           against the archived 192-tune file (byte-identical rows required)
#   smoke   first 2 batches (16 rows) of sel808 -> OUT/check_16
#   full    all 808 rows of sel808 -> OUT/sel808
# OUT = Iteration_01/newsets/trivsel_1203/triviaqa/MODEL. Markers Iteration_01/logs/newsets_20261119/TRIVSEL_GEN_<TAG>_DONE /
# _FAILED; log trivsel_gen_<TAG>_1203.log (same dir).
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
MODEL=${1:?model}; TAG=${2:?tag}; shift 2
[ $# -ge 1 ] || { echo "no arms" >&2; exit 2; }
MODE=${TRIVSEL_MODE:-full}
L=Iteration_01/logs/newsets_20261119
LOG=$L/trivsel_gen_${TAG}_1203.log
case $MODEL in
  llama3.1-8b) NCARD=1; NEED=20000 ;;
  qwen3.5-9b) NCARD=1; NEED=24000 ;;
  qwen3.8-27b) NCARD=2; NEED=34000 ;;
  *) echo "model $MODEL not set up" >&2; exit 2 ;;
esac
# cards to try (lock files .gpu<N>.lock): qwen3.5-9b card 2, qwen3.8-27b cards 0+1 (task brief); override TRIVSEL_CARDS
case $MODEL in qwen3.5-9b) DEFC="2" ;; qwen3.8-27b) DEFC="0 1" ;; *) DEFC="0 1 2" ;; esac
CARDS=${TRIVSEL_CARDS:-$DEFC}
CFG_F=Iteration_01/code/configs/newsets/frozen_models_20261119.json
CFG_R=Iteration_01/code/configs/newsets/relayer_1128_models.json
CFG_Q9C=$L/q9e9_models_crun_1202.json
OBANK=Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl
NBANK=Iteration_01/newsets/bank/triviaqa_bank_sel808_20261203.jsonl
OD=Iteration_01/newsets/trivsel_1203/triviaqa/$MODEL
ENTRY=Iteration_01/diag/trivsel_nsgen_1203.py
PY=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG_R $MODEL) || exit 2
PYF=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG_F $MODEL) || exit 2
[ "$PY" = "$PYF" ] || { echo "python differs between configs" >&2; exit 2; }
say() { echo "$(date '+%F %T') trivsel $TAG ($MODE): $*" >> $LOG; }
fail() { release; say "FAILED: $*"; touch $L/TRIVSEL_GEN_${TAG}_FAILED; exit 1; }
got=(); FDS=()
release() { local f; for f in "${FDS[@]}"; do exec {f}>&-; done; [ ${#got[@]} -gt 0 ] && say "released card(s) ${got[*]}"; got=(); FDS=(); }
rm -f $L/TRIVSEL_GEN_${TAG}_DONE $L/TRIVSEL_GEN_${TAG}_FAILED
case $MODE in
  replay) SPLIT=tune; ITEMS=$OBANK; OUT=$OD/replay8; FB=(--first-batches 1) ;;
  smoke) SPLIT=sel808; ITEMS=$NBANK; OUT=$OD/check_16; FB=(--first-batches 2) ;;
  full) SPLIT=sel808; ITEMS=$NBANK; OUT=$OD/sel808; FB=() ;;
  *) echo "mode $MODE" >&2; exit 2 ;;
esac
# arms grouped by the config that made their 192-tune file
PLAIN=(); WR=(); Q9C=()
for a in "$@"; do
  if [[ $a != *:* ]]; then PLAIN+=($a)
  elif [ $MODEL = qwen3.5-9b ] && [[ $a == *:C* ]]; then Q9C+=($a)
  else WR+=($a); fi
done
[ ${#Q9C[@]} -eq 0 ] || [ -s $CFG_Q9C ] || { echo "no $CFG_Q9C" >&2; exit 2; }
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); entry sha256 $(sha256sum $ENTRY | cut -c1-16); bank sha256 $(sha256sum $ITEMS | cut -c1-16); plain [${PLAIN[*]}] write [${WR[*]}] q9C [${Q9C[*]}]"
mkdir -p $OUT || fail mkdir
while [ ${#got[@]} -lt $NCARD ]; do
  for g in $CARDS; do
    exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail lock
    if flock -n $fd; then
      use=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1==g{print $2}')
      if [[ $use =~ ^[0-9]+$ ]] && ((use + NEED <= 66560)); then got+=($g); FDS+=($fd)
        [ ${#got[@]} -ge $NCARD ] && break; continue; fi
    fi
    exec {fd}>&-
  done
  [ ${#got[@]} -lt $NCARD ] && { for f in "${FDS[@]}"; do exec {f}>&-; done; got=(); FDS=(); sleep 30; }
done
dev=$(IFS=,; echo "${got[*]}")
say "card(s) $dev"
dexec=(docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e CUDA_VISIBLE_DEVICES=$dev -w $W truth_dec $PY -I $W/$ENTRY)
common=(--model $MODEL --task triviaqa --items $W/$ITEMS --split $SPLIT --out $W/$OUT "${FB[@]}")
T0=$(date +%s)
if [ ${#PLAIN[@]} -gt 0 ]; then "${dexec[@]}" plain gen --models $W/$CFG_F "${common[@]}" --arms "${PLAIN[@]}" >> $LOG 2>&1 || fail "plain arms"; fi
if [ ${#WR[@]} -gt 0 ]; then "${dexec[@]}" prompt gen --models $W/$CFG_R "${common[@]}" --arms "${WR[@]}" >> $LOG 2>&1 || fail "write arms"; fi
if [ ${#Q9C[@]} -gt 0 ]; then "${dexec[@]}" prompt gen --models $W/$CFG_Q9C "${common[@]}" --arms "${Q9C[@]}" >> $LOG 2>&1 || fail "q9 C arms"; fi
release
say "generation done after $(( $(date +%s) - T0 )) s"
if [ $MODE = replay ]; then
  python3 Iteration_01/diag/trivsel_replay_cmp_1203.py $MODEL $OUT "$@" >> $LOG 2>&1 || fail "replay differs"
  say "replay identical"
fi
touch $L/TRIVSEL_GEN_${TAG}_DONE
