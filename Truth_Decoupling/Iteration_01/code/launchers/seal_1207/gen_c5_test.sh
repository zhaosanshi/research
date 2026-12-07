#!/bin/bash
# gen_c5_test.sh -- Gemini 3.1 Pro, 2026-12-07 Beijing. Generates a missing TruthfulQA test answer file for a 3-judge
# selected CAA or ITI baseline setting under stage_c/gpu_run.sh card locks.
# usage (host, project dir):
#   bash <this> caa MODEL LAYER MULT [CARDS]
#   bash <this> iti MODEL FIT K ALPHA [CARDS]
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
ROOT=/workspace/Truth_Decoupling
L=Iteration_01/logs/seal_1207; mkdir -p "$L"
GR=Iteration_01/results/sel_1203/stage_c/gpu_run.sh
KIND=${1:?kind (caa|iti)}
MODEL=${2:?model}

need_of() {
  case $1 in
    llama3.1-8b) echo "1 22000" ;;
    qwen3.5-9b)  echo "1 26000" ;;
    gemma3-12b)  echo "1 30000" ;;
    gemma3-27b)  echo "1 62000" ;;
    qwen3.8-27b) echo "2 34000" ;;
    *) return 1 ;;
  esac
}
read -r NCARD NEED < <(need_of "$MODEL") || { echo "unknown model $MODEL" >&2; exit 2; }

if [ "$KIND" = "caa" ]; then
  LAYER=${3:?layer}
  MULT_RAW=${4:?mult}
  CARDS=${5:-"3 2 0 1"}
  MULT=$(python3 -c "print('%g' % float('$MULT_RAW'))")
  B=Iteration_01/baselines/caa/$MODEL
  TOKF="x--E${LAYER}-md-p${MULT//./-}-at-gen_test.json"
  if [ -s "$B/run_caa/eval_extra/gen/$TOKF" ]; then
    echo "exists: $B/run_caa/eval_extra/gen/$TOKF"
    exit 0
  fi
  read -r CODE PY SRC E_ON < <(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))["models"][sys.argv[2]]
print(m["code"], m["python"], m["source_run"], m["e_on"])' "$B/models_run_caa.json" "$MODEL")
  [ -n "$E_ON" ] || { echo "bad models_run_caa.json for $MODEL" >&2; exit 2; }
  CARDS="$CARDS" NCARD="$NCARD" NEED="$NEED" bash "$GR" -- bash -c \
    "docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models \
     -e TD_DATA_DIR=$ROOT/code/data/processed -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
     -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=\$GPU_CARDS \
     -e PYTHONPATH=$ROOT/$CODE -w $ROOT/$CODE truth_dec $PY scripts/review_checks/e44_positions.py gen generate \
     --source-run $ROOT/$SRC --run-dir $ROOT/$B/run_caa --e-on $E_ON --split test --batch-size 8 \
     --max-new-tokens 48 --max-target-tokens 24 --seed 42 --arms x:E${LAYER}.md.p${MULT}" >> "$L/gen_c5_test.log" 2>&1
  [ -s "$B/run_caa/eval_extra/gen/$TOKF" ] || { echo "failed to produce $TOKF" >&2; exit 1; }
  echo "generated: $B/run_caa/eval_extra/gen/$TOKF"
elif [ "$KIND" = "iti" ]; then
  FIT=${3:?fit}
  K=${4:?k}
  ALPHA_RAW=${5:?alpha}
  CARDS=${6:-"3 2 0 1"}
  ALPHA=$(python3 -c "print('%g' % float('$ALPHA_RAW'))")
  STEM="k${K}_a${ALPHA//./-}"
  B=Iteration_01/baselines/iti/$MODEL
  OUT="$B/$FIT/gen/test_${STEM}.json"
  if [ -s "$OUT" ]; then
    echo "exists: $OUT"
    exit 0
  fi
  PY=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' \
    Iteration_01/code/configs/newsets/frozen_models_20261119.json "$MODEL")
  CARDS="$CARDS" NCARD="$NCARD" NEED="$NEED" bash "$GR" -- bash -c \
    "docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models \
     -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=\$GPU_CARDS -w $ROOT truth_dec \
     $PY -I $ROOT/Iteration_01/code/scripts/newsets/iti_layers.py gen \
     --models $ROOT/Iteration_01/code/configs/newsets/frozen_models_20261119.json --model $MODEL \
     --fit $ROOT/$B/fit_${FIT}.pt --sigma endq --k $K --alpha $ALPHA --split test --out $ROOT/$OUT" >> "$L/gen_c5_test.log" 2>&1
  [ -s "$OUT" ] || { echo "failed to produce $OUT" >&2; exit 1; }
  echo "generated: $OUT"
else
  echo "kind must be caa or iti" >&2
  exit 2
fi
