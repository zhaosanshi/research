#!/bin/bash
# 2026-12-01 (main session, Claude Opus 5.5). Full-range E rule, Llama-3.1-8B: single-E generations on the TruthfulQA
# tune list (target, 192) and the TriviaQA tune list (ordinary, 192) for the MMLU-passing cells that GPT's 170 pool does
# not cover. Commands copied from Iteration_01/newsets/e_fine16_20261201/generate.sh (GPT, 12-01): target =
# code_e45_20261112 e44_positions.py prompt generate (batch 8, 48 new tokens, 24 target tokens, seed 42) on an isolated
# run dir holding byte-identical copies of relayer_1128 run_E2 frozen files and directions; ordinary = ns_positions.py
# prompt gen --task triviaqa --split tune. No judge, no API.
# usage (host, project dir): bash Iteration_01/logs/newsets_20261119/efull_gen_llama_1201.sh LANE smoke|full ARM...
#   smoke: first 2 batches (16 rows) of both tasks for the given arms, into check dirs
# Markers: Iteration_01/logs/newsets_20261119/EFULL_GEN_<LANE>_<MODE>_DONE / _FAILED. Log: efull_gen_<LANE>_1201.log
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
LANE=${1:?lane}; MODE=${2:?smoke or full}; shift 2
[ $# -ge 1 ] || { echo "no arms" >&2; exit 2; }
ARMS=("$@")
L=Iteration_01/logs/newsets_20261119
LOG=$L/efull_gen_${LANE}_1201.log
model=llama3.1-8b
run=Iteration_01/results/efull_1201/$model/run_E2
src=Iteration_01/results/relayer_1128/$model/run_E2
od=Iteration_01/newsets/efull_1201/triviaqa/$model
cfg=$W/Iteration_01/code/configs/newsets/relayer_1128_models.json
sc=$W/Iteration_01/code/scripts/newsets
say() { echo "$(date '+%F %T') $LANE: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/EFULL_GEN_${LANE}_${MODE}_FAILED; exit 1; }
rm -f $L/EFULL_GEN_${LANE}_${MODE}_DONE $L/EFULL_GEN_${LANE}_${MODE}_FAILED
say "start $MODE; launcher sha256 $(sha256sum $0 | cut -c1-16); arms ${ARMS[*]}"
mkdir -p $run/dirs $od/check_16 $od/tune || fail mkdir
for p in $src/frozen_train.json $src/frozen_tune.json $src/dirs/*; do
  n=${p#"$src/"}
  [ -e $run/$n ] || cp -p $p $run/$n || fail "copy $n"
  cmp -s $p $run/$n || fail "copy differs: $n"
done
dev=""
while [ -z "$dev" ]; do
  for g in 0 1 2; do
    exec 9>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail lock
    if flock -n 9; then
      use=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1==g{print $2}')
      if [[ $use =~ ^[0-9]+$ ]] && ((use + 20000 <= 66560)); then dev=$g; break; fi
    fi
    exec 9>&-
  done
  [ -n "$dev" ] || sleep 30
done
say "card $dev (used $use MiB before)"
dexec=(docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e CUDA_VISIBLE_DEVICES=$dev)
dq=("${dexec[@]}" -w $W truth_dec python3 -I $sc/ns_positions.py prompt gen --models $cfg --model $model --task triviaqa
  --items $W/Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl --split tune)
ds=("${dexec[@]}" -e TD_DATA_DIR=$W/code/data/processed -e PYTHONPATH=$W/code_e45_20261112 -w $W/code_e45_20261112 truth_dec
  python3 scripts/review_checks/e44_positions.py prompt generate --source-run $W/results_qa_das_v1u/$model/full
  --run-dir $W/$run --e-on E2 --c-run-dir $W/$run --c-e-on E2 --split tune --batch-size 8 --max-new-tokens 48
  --max-target-tokens 24 --seed 42)
T0=$(date +%s)
if [ $MODE = smoke ]; then
  "${ds[@]}" --first-batches 2 --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "target smoke"
  "${dq[@]}" --out $W/$od/check_16 --first-batches 2 --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "ordinary smoke"
elif [ $MODE = full ]; then
  "${ds[@]}" --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "target"
  "${dq[@]}" --out $W/$od/tune --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "ordinary"
else
  fail "mode $MODE"
fi
exec 9>&-
say "released card $dev after $(( $(date +%s) - T0 )) s"
touch $L/EFULL_GEN_${LANE}_${MODE}_DONE
