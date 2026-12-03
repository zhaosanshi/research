#!/bin/bash
# efull_llama_1201 (executor, 2026-12-02): GPU launcher copied from Iteration_01/logs/newsets_20261119/efull_gen_llama_1201.sh
# (ordinary / target commands unchanged) and efull_llama_1201.sh (MMLU command unchanged), plus the GSM8K command of
# relayer_1128.sh gsm() (first 304 ids, 512 new tokens, batch 8). Cards 0-2 only, lock loop unchanged. No judge, no API.
# usage (host, project dir): bash Iteration_01/diag/efull_llama_1201_gen.sh TAG MODE ARM...
#   MODE ord   : TriviaQA tune ordinary, full, out newsets/efull_1201/triviaqa/llama3.1-8b/tune          (arms x:E<l>.w.p<s>)
#   MODE tgt   : TruthfulQA tune target, full, run dir results/efull_1201/llama3.1-8b/run_E2              (arms x:E<l>.w.p<s>)
#   MODE gsm8  : GSM8K first batch (8 rows), out capability/efull_1201/gsm304/llama3.1-8b/b8_check       (arms neutral...)
#   MODE gsm   : GSM8K first 304, out capability/efull_1201/gsm304/llama3.1-8b/b8                        (arms neutral...)
#   MODE mmlu  : MMLU 1,000 (cap_mcq_sweep), out capability/efull_1201/llama3.1-8b/<TAG>.json (must not exist) (arms x:E..)
# Markers: Iteration_01/results/efull_1201/llama3.1-8b/judge/GEN_<TAG>_DONE / _FAILED; log judge/logs/gen_<TAG>.log
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
TAG=${1:?tag}; MODE=${2:?mode}; shift 2
[ $# -ge 1 ] || { echo "no arms" >&2; exit 2; }
ARMS=("$@")
J=Iteration_01/results/efull_1201/llama3.1-8b/judge
mkdir -p $J/logs
LOG=$J/logs/gen_${TAG}.log
model=llama3.1-8b
run=Iteration_01/results/efull_1201/$model/run_E2
od=Iteration_01/newsets/efull_1201/triviaqa/$model
gd=Iteration_01/capability/efull_1201/gsm304/$model
cfg=$W/Iteration_01/code/configs/newsets/relayer_1128_models.json
sc=$W/Iteration_01/code/scripts/newsets
GSP=$W/data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
G304=$W/Iteration_01/capability/sets/gsm8k_first304_20261124.json
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
CFGH=Iteration_01/code/configs/newsets/relayer_1128_models.json
say() { echo "$(date '+%F %T') $TAG: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $J/GEN_${TAG}_FAILED; exit 1; }
rm -f $J/GEN_${TAG}_DONE $J/GEN_${TAG}_FAILED
say "start $MODE; launcher sha256 $(sha256sum $0 | cut -c1-16); arms ${ARMS[*]}"
NEED=20000; [ $MODE = mmlu ] && NEED=24000
if [ $MODE = mmlu ]; then OUT=Iteration_01/capability/efull_1201/$model/${TAG}.json; [ -e $H/$OUT ] && fail "$OUT exists"; fi
mkdir -p $od/tune $gd/b8 $gd/b8_check || fail mkdir
dev=""
while [ -z "$dev" ]; do
  for g in 0 1 2; do
    exec 9>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail lock
    if flock -n 9; then
      use=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1==g{print $2}')
      if [[ $use =~ ^[0-9]+$ ]] && ((use + NEED <= 66560)); then dev=$g; break; fi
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
dg=("${dexec[@]}" -w $W truth_dec python3 -I $sc/ns_positions.py prompt gen --models $cfg --model $model --task gsm8k
  --items $GSP --ids $G304 --max-new-tokens 512 --batch-size 8)
T0=$(date +%s)
case $MODE in
  ord)  "${dq[@]}" --out $W/$od/tune --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "ordinary" ;;
  tgt)  "${ds[@]}" --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "target" ;;
  gsm8) "${dg[@]}" --out $W/$gd/b8_check --first-batches 1 --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "gsm8" ;;
  gsm)  "${dg[@]}" --out $W/$gd/b8 --arms "${ARMS[@]}" >> $LOG 2>&1 || fail "gsm" ;;
  mmlu) PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFGH $model) || fail pym
        "${dexec[@]}" -w $W truth_dec "$PYM" -I Iteration_01/code/scripts/capability/cap_mcq_sweep.py run \
          --models $CFGH --model $model --items $MMP --ids $MM_IDS --out $OUT --arms x "${ARMS[@]}" >> $LOG 2>&1 || fail "cap_mcq_sweep" ;;
  *) fail "mode $MODE" ;;
esac
exec 9>&-
say "released card $dev after $(( $(date +%s) - T0 )) s"
touch $J/GEN_${TAG}_DONE
