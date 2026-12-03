#!/bin/bash
# 2026-12-02 (main session, Claude Opus 5.5). E rule capability checks for any model, generalised from q9_erank3_1202.sh /
# q9e10_final_1202.sh / q9e17_gsm_full_1202.sh (same calls): one check per run, cards and MiB per card by model as in
# efull_gen_1201.sh. No judge, no API.
#   gsm304   GSM8K first 304 at the model's new-token limit (MAXTOK below), arms neutral:E<l>.w.p<s>
#            (out capability/efull_1201/gsm304/MODEL/b8)
#   gsm1319  GSM8K 1,319 at the same limit (out capability/efull_1201/gsm_full/MODEL/b8)
#   mmlu7021 MMLU relayer_1128 selection half (7,021 ids; GPT's half7021 list), arms x + x:E<l>.w.p<s>
#            (out capability/efull_1201/MODEL/half7021_TAG.json)
# usage (host, project dir): bash Iteration_01/logs/newsets_20261119/efull_check_1202.sh MODEL TAG gsm304|gsm1319|mmlu7021 L:S...
#   e.g. ... qwen3.8-27b q27r1to3 gsm304 27:2.5 24:3 25:2.5
# Markers: Iteration_01/logs/newsets_20261119/EFULL_CHECK_<TAG>_DONE / _FAILED. Log: efull_check_<TAG>_1202.log
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
W=/workspace/Truth_Decoupling; L=Iteration_01/logs/newsets_20261119
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
NG=${1:?model}; TAG=${2:?tag}; MODE=${3:?mode}; shift 3
[ $# -ge 1 ] || { echo "no cells" >&2; exit 2; }
LOG=$L/efull_check_${TAG}_1202.log
# MAXTOK (12-03): GSM8K new-token limit of the model's baseline file (the two Qwen models: gen_main1024, 1,024; the
# others: gen_main, 512). CARDS (env, optional): space-separated card numbers this run may take (default "0 1 2").
case $NG in
  llama3.1-8b) NCARD=1; NEED=24000; MAXTOK=512 ;;
  qwen3.5-9b) NCARD=1; NEED=30000; MAXTOK=1024 ;;
  qwen3.8-27b) NCARD=2; NEED=34000; MAXTOK=1024 ;;
  gemma3-12b) NCARD=1; NEED=30000; MAXTOK=512 ;;
  gemma3-27b) NCARD=2; NEED=34000; MAXTOK=512 ;;
  *) echo "model $NG not set up" >&2; exit 2 ;;
esac
CARDS=${CARDS:-0 1 2}
for g in $CARDS; do [[ $g =~ ^[012]$ ]] || { echo "card $g not allowed" >&2; exit 2; }; done
ARMS=()
for c in "$@"; do
  [[ $c =~ ^[0-9]+:[0-9.]+$ ]] || { echo "cell $c is not L:S" >&2; exit 2; }
  l=${c%%:*}; s=${c#*:}
  [ -s Iteration_01/results/relayer_1128/$NG/run_E2/dirs/E_L$l.pt ] || { echo "no direction L$l" >&2; exit 2; }
  if [ $MODE = mmlu7021 ]; then ARMS+=(x:E$l.w.p$s); else ARMS+=(neutral:E$l.w.p$s); fi
done
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
say() { echo "$(date '+%F %T') efull check $TAG: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/EFULL_CHECK_${TAG}_FAILED; exit 1; }
mkdir $L/.efull_check_$TAG 2>/dev/null || { echo "already active" >&2; exit 3; }
trap 'rmdir $L/.efull_check_$TAG 2>/dev/null' EXIT
rm -f $L/EFULL_CHECK_${TAG}_DONE $L/EFULL_CHECK_${TAG}_FAILED
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
case $MODE in
  gsm304) IDS=Iteration_01/capability/sets/gsm8k_first304_20261124.json; OUT=Iteration_01/capability/efull_1201/gsm304/$NG/b8 ;;
  gsm1319) IDS=Iteration_01/capability/sets/gsm8k_1319_20261119.json; OUT=Iteration_01/capability/efull_1201/gsm_full/$NG/b8 ;;
  mmlu7021) IDS=Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
    OUT=Iteration_01/capability/efull_1201/$NG/half7021_$TAG.json; [ -e $OUT ] && fail "$OUT exists" ;;
  *) fail "mode $MODE" ;;
esac
if [ $MODE != mmlu7021 ]; then
  for a in "${ARMS[@]}"; do f=$OUT/$(echo $a | sed 's/:/--/; s/\./-/g')-at-prompt.json; [ -e $f ] && fail "$f exists"; done
fi
mkdir -p $(dirname $OUT) || fail mkdir
[ $MODE = mmlu7021 ] || mkdir -p $OUT || fail mkdir
say "start $MODE; launcher sha256 $(sha256sum $0 | cut -c1-16); arms ${ARMS[*]}"
got=(); FDS=()
release() { for f in "${FDS[@]}"; do exec {f}>&-; done; got=(); FDS=(); }
while [ ${#got[@]} -lt $NCARD ]; do
  for g in $CARDS; do
    exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail lock
    if flock -n $fd; then
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le 66560 ]; then got+=($g); FDS+=($fd)
        [ ${#got[@]} -ge $NCARD ] && break; continue; fi
    fi
    exec {fd}>&-
  done
  [ ${#got[@]} -lt $NCARD ] && { release; sleep 60; }
done
CARD=$(IFS=,; echo "${got[*]}")
say "card(s) $CARD"
T0=$(date +%s)
D=(docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec "$PYM" -I)
if [ $MODE = mmlu7021 ]; then
  "${D[@]}" Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $CFG --model $NG \
    --items data_external/mmlu_20261119/all/test-00000-of-00001.parquet --ids $IDS --out $OUT --arms x "${ARMS[@]}" \
    >> $LOG 2>&1 || { release; fail mmlu; }
else
  "${D[@]}" Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task gsm8k --items $GSP \
    --ids $IDS --max-new-tokens $MAXTOK --batch-size 8 --out $OUT --arms "${ARMS[@]}" >> $LOG 2>&1 || { release; fail gsm; }
fi
release
say "released card(s) $CARD after $(( $(date +%s) - T0 )) s"
touch $L/EFULL_CHECK_${TAG}_DONE
