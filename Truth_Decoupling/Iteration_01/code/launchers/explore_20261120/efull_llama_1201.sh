#!/bin/bash
# 2026-12-01 (main session, Claude Opus 5.5). Full-range E rule, option "every layer 30-80%, strengths 0.5..4", first model
# Llama-3.1-8B only. MMLU 1,000 cells of the grid that no earlier file has (inventory 12-01 17h: every other cell of layers
# 9..24 x 0.5..4 exists in capability/depthscan, layermap, sweep or relayer_1128/mmlu1000 with the same ids list, protocol
# cap_mcq_sweep_v1, positions content, model identity ef17e830 and the same per-layer gap as relayer_1128 run_E2).
# Missing: layers 9, 11, 13 x 2.5, 3, 3.5, 4 (12 arms). No judge, no API.
# usage (host, from /data/sanshizhao/Truth_Decoupling): bash Iteration_01/logs/newsets_20261119/efull_llama_1201.sh
# Markers: Iteration_01/logs/newsets_20261119/EFULL_LLAMA_MMLU_DONE / _FAILED. Log: .../efull_llama_1201.log
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
W=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
MAXMIB=66560; NEED=24000
NG=llama3.1-8b
OUT=Iteration_01/capability/efull_1201/$NG/m1.json
ARMS=""
for l in 9 11 13; do for s in 2.5 3 3.5 4; do ARMS="$ARMS x:E$l.w.p$s"; done; done
LOG=$L/efull_llama_1201.log
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
say() { echo "$(date '+%F %T') efull llama: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/EFULL_LLAMA_MMLU_FAILED; exit 1; }
mkdir $L/.efull_llama 2>/dev/null || { echo "already active" >&2; exit 3; }
trap 'rmdir $L/.efull_llama 2>/dev/null' EXIT
rm -f $L/EFULL_LLAMA_MMLU_DONE $L/EFULL_LLAMA_MMLU_FAILED
[ -e $HOST/$OUT ] && fail "$OUT exists"
for l in 9 11 13; do [ -s $HOST/Iteration_01/results/relayer_1128/$NG/run_E2/dirs/E_L$l.pt ] || fail "no direction L$l"; done
mkdir -p $(dirname $HOST/$OUT) || fail mkdir
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); arms$ARMS"
CARD=""
while [ -z "$CARD" ]; do
  for g in 0 1 2; do
    exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "lock file"
    if flock -n $fd; then
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then CARD=$g; break; fi
    fi
    exec {fd}>&-
  done
  [ -z "$CARD" ] && { say "no card free; waiting"; sleep 60; }
done
say "card $CARD"
T0=$(date +%s)
docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e CUDA_VISIBLE_DEVICES="$CARD" -w $W truth_dec "$PYM" -I Iteration_01/code/scripts/capability/cap_mcq_sweep.py run \
  --models $CFG --model $NG --items $MMP --ids $MM_IDS --out $OUT --arms x $ARMS >> $LOG 2>&1 || { exec {fd}>&-; fail "cap_mcq_sweep"; }
exec {fd}>&-
say "released card $CARD after $(( $(date +%s) - T0 )) s"
touch $L/EFULL_LLAMA_MMLU_DONE
