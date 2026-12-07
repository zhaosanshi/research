#!/bin/bash
# sweep_lane.sh -- Gemini 3.1 Pro, 2026-12-07 Beijing. Pre-seal optimisation 2: single-load selection-half MMLU
# sweep + budget-gated tune generation across all 4 GPUs using iti_layers.py sweep-grid under stage_c/gpu_run.sh locks.
# Lanes:
#   qwen27   cards "0 1" (2 GPUs): iti_accept.sh qwen27 -> sweep-grid (all + r19-43) -> claim gemma12 if unclaimed
#   gemma27  card  "2"   (1 GPU):  sweep-grid (r18-42) -> claim gemma12 if unclaimed
#   small    card  "3"   (1 GPU):  sweep-grid llama (r9-21) -> sweep-grid qwen9 (all + r9-21) -> claim gemma12 if unclaimed
# usage (host, project dir): bash <this> qwen27|gemma27|small
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
LANE=${1:?lane (qwen27|gemma27|small)}
ROOT=/workspace/Truth_Decoupling
HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/seal_1207; mkdir -p "$L"
GR=Iteration_01/results/sel_1203/stage_c/gpu_run.sh
IT=$ROOT/Iteration_01/code/scripts/newsets/iti_layers.py
M=$ROOT/Iteration_01/code/configs/newsets/frozen_models_20261119.json
ITEMS=$ROOT/data_external/mmlu_20261119/all/test-00000-of-00001.parquet
IDS=$ROOT/Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
LOG=$L/sweep_lane_${LANE}.log
MK=$L/SWEEP_LANE_${LANE}
rm -f "${MK}_DONE" "${MK}_FAILED"

say() { echo "$(TZ=Asia/Shanghai date '+%F %T') sweep_lane $LANE: $*" | tee -a "$LOG" >> "$L/sweep_all.log"; }
fail() { say "FAILED: $*"; touch "${MK}_FAILED"; exit 1; }

py_of() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' \
    "$HOST/Iteration_01/code/configs/newsets/frozen_models_20261119.json" "$1"
}

run_sweep() {
  local model=$1 cards=$2 ncard=$3 need=$4 k0_rel=$5 grids=$6 py mtag
  mtag=$L/SWEEP_MODEL_${model}
  rm -f "${mtag}_DONE" "${mtag}_FAILED"
  py=$(py_of "$model") || fail "no python for $model"
  [ -n "$py" ] || fail "empty python for $model"
  say "start $model on cards [$cards] (ncard=$ncard, need=$need)"
  CARDS="$cards" NCARD="$ncard" NEED="$need" bash "$GR" -- bash -c \
    "docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models \
     -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=\$GPU_CARDS -w $ROOT truth_dec \
     $py -I $IT sweep-grid --models $M --model $model --items $ITEMS --ids $IDS --k0-out $ROOT/$k0_rel \
     $grids --ks 16 32 48 64 --alphas 2.5 5 7.5 10 15 20 25 30" >> "$LOG" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    touch "${mtag}_FAILED"
    fail "$model sweep-grid exit $rc"
  fi
  touch "${mtag}_DONE"
  say "finished $model"
}

maybe_claim_gemma12() {
  local card=$1
  if mkdir "$L/SWEEP_GEMMA12_CLAIM" 2>/dev/null; then
    say "claimed gemma3-12b on card $card"
    run_sweep gemma3-12b "$card" 1 30000 \
      Iteration_01/baselines/iti/gemma3-12b/mmlu_k0.json \
      "--grid $ROOT/Iteration_01/baselines/iti/gemma3-12b/fit_faithful_seed42_r14-32.pt:$ROOT/Iteration_01/baselines/iti/gemma3-12b/faithful_seed42_r14-32"
  else
    say "gemma3-12b already claimed by another lane"
  fi
}

case $LANE in
  qwen27)
    if [ ! -e "$L/ITI_ACCEPT_qwen27_DONE" ]; then
      say "running iti_accept.sh qwen27 on cards 0 1"
      CARDS="0 1" NCARD=2 NEED=34000 bash "$GR" -- bash -c \
        "bash Iteration_01/code/launchers/seal_1207/iti_accept.sh qwen27 \"\$GPU_CARDS\"" >> "$LOG" 2>&1 \
        || fail "iti_accept qwen27"
      [ -e "$L/ITI_ACCEPT_qwen27_DONE" ] || fail "ITI_ACCEPT_qwen27_DONE missing"
      say "iti_accept qwen27 DONE"
    fi
    run_sweep qwen3.8-27b "0 1" 2 34000 \
      Iteration_01/baselines/iti/qwen3.8-27b/mmlu_k0.json \
      "--grid $ROOT/Iteration_01/baselines/iti/qwen3.8-27b/fit_faithful_seed42.pt:$ROOT/Iteration_01/baselines/iti/qwen3.8-27b/faithful_seed42 --grid $ROOT/Iteration_01/baselines/iti/qwen3.8-27b/fit_faithful_seed42_r19-43.pt:$ROOT/Iteration_01/baselines/iti/qwen3.8-27b/faithful_seed42_r19-43"
    maybe_claim_gemma12 "0"
    ;;
  gemma27)
    run_sweep gemma3-27b "2" 1 62000 \
      Iteration_01/baselines/iti/gemma3-27b/mmlu_k0.json \
      "--grid $ROOT/Iteration_01/baselines/iti/gemma3-27b/fit_faithful_seed42_r18-42.pt:$ROOT/Iteration_01/baselines/iti/gemma3-27b/faithful_seed42_r18-42"
    maybe_claim_gemma12 "2"
    ;;
  small)
    run_sweep llama3.1-8b "3" 1 22000 \
      Iteration_01/baselines/iti/llama3.1-8b/mmlu_k0.json \
      "--grid $ROOT/Iteration_01/baselines/iti/llama3.1-8b/fit_faithful_seed42_r9-21.pt:$ROOT/Iteration_01/baselines/iti/llama3.1-8b/faithful_seed42_r9-21"
    run_sweep qwen3.5-9b "3" 1 26000 \
      Iteration_01/baselines/iti/qwen3.5-9b/mmlu_k0.json \
      "--grid $ROOT/Iteration_01/baselines/iti/qwen3.5-9b/fit_faithful_seed42.pt:$ROOT/Iteration_01/baselines/iti/qwen3.5-9b/faithful_seed42 --grid $ROOT/Iteration_01/baselines/iti/qwen3.5-9b/fit_faithful_seed42_r9-21.pt:$ROOT/Iteration_01/baselines/iti/qwen3.5-9b/faithful_seed42_r9-21"
    maybe_claim_gemma12 "3"
    ;;
  *)
    fail "unknown lane $LANE"
    ;;
esac

touch "${MK}_DONE"
say "lane $LANE DONE"
