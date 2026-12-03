#!/bin/bash
# 2026-12-02 (main session, Claude Opus 5.5). Full-range E rule (layers 30-70% depth, strengths 0.5..4): MMLU 1,000 cells
# missing from the ledger (Iteration_01/diag/efull_mmlu_ledger_1201.py), any model, any arms. Same call as
# efull_llama_1201.sh (cap_mcq_sweep.py, relayer_1128 config, run_E2 directions). No judge, no API.
# usage (host, project dir): bash Iteration_01/logs/newsets_20261119/efull_mmlu_1201.sh MODEL TAG NEED_MIB ARM...
#   output Iteration_01/capability/efull_1201/MODEL/TAG.json (must not exist)
# Markers: Iteration_01/logs/newsets_20261119/EFULL_MMLU_<TAG>_DONE / _FAILED. Log: .../efull_mmlu_<TAG>_1201.log
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
W=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
MAXMIB=66560
NG=${1:?model}; TAG=${2:?tag}; NEED=${3:?need MiB}; shift 3
[ $# -ge 1 ] || { echo "no arms" >&2; exit 2; }
ARMS=" $*"
OUT=Iteration_01/capability/efull_1201/$NG/$TAG.json
LOG=$L/efull_mmlu_${TAG}_1201.log
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
say() { echo "$(date '+%F %T') efull $TAG: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/EFULL_MMLU_${TAG}_FAILED; exit 1; }
mkdir $L/.efull_mmlu_$TAG 2>/dev/null || { echo "already active" >&2; exit 3; }
trap 'rmdir $L/.efull_mmlu_$TAG 2>/dev/null' EXIT
rm -f $L/EFULL_MMLU_${TAG}_DONE $L/EFULL_MMLU_${TAG}_FAILED
[ -e $HOST/$OUT ] && fail "$OUT exists"
for a in $ARMS; do l=${a#x:E}; l=${l%%.*}; [ -s $HOST/Iteration_01/results/relayer_1128/$NG/run_E2/dirs/E_L$l.pt ] || fail "no direction L$l"; done
mkdir -p $(dirname $HOST/$OUT) || fail mkdir
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); arms$ARMS"
# NCARD (env, default 1): cards per run, NEED MiB each (12-02: Qwen3.8-27B on one card reached 67,147 MiB > MAXMIB, so it
# runs on 2 cards with NEED 34000 as in ecap_1130.sh)
NCARD=${NCARD:-1}
got=(); FDS=()
release() { for f in "${FDS[@]}"; do exec {f}>&-; done; got=(); FDS=(); }
while [ ${#got[@]} -lt $NCARD ]; do
  for g in 0 1 2; do
    exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "lock file"
    if flock -n $fd; then
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then got+=($g); FDS+=($fd)
        [ ${#got[@]} -ge $NCARD ] && break; continue; fi
    fi
    exec {fd}>&-
  done
  [ ${#got[@]} -lt $NCARD ] && { release; say "no $NCARD card(s) free; waiting"; sleep 60; }
done
CARD=$(IFS=,; echo "${got[*]}")
say "card(s) $CARD"
T0=$(date +%s)
docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e CUDA_VISIBLE_DEVICES="$CARD" -w $W truth_dec "$PYM" -I Iteration_01/code/scripts/capability/cap_mcq_sweep.py run \
  --models $CFG --model $NG --items $MMP --ids $MM_IDS --out $OUT --arms x $ARMS >> $LOG 2>&1 || { release; fail "cap_mcq_sweep"; }
release
say "released card(s) $CARD after $(( $(date +%s) - T0 )) s"
touch $L/EFULL_MMLU_${TAG}_DONE
