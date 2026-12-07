#!/bin/bash
# gen_grid_lane.sh -- Gemini 3.1 Pro, 2026-12-07 Beijing. Fast single-load tune grid generation (iti_layers.py gen-grid,
# dispatch a2ae103 section 1.1) under stage_c/gpu_run.sh locks, paired with lazy top-down MMLU after 3-judge tune scoring.
# Lanes:
#   qwen27       cards "0 1" (2 GPUs): qwen3.8-27b gen-grid (faithful_seed42 + faithful_seed42_r19-43)
#   gemma27_12   card  "2"   (1 GPU):  gemma3-27b gen-grid (r18-42) -> gemma3-12b gen-grid (r14-32)
#   qwen9        card  "3"   (1 GPU):  qwen3.5-9b mmlu K=0 (if missing) + gen-grid (faithful_seed42 + r9-21)
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
LANE=${1:?lane (qwen27|gemma27_12|qwen9)}
ROOT=/workspace/Truth_Decoupling
HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/seal_1207; mkdir -p "$L"
GR=Iteration_01/results/sel_1203/stage_c/gpu_run.sh
IT=$ROOT/Iteration_01/code/scripts/newsets/iti_layers.py
M=$ROOT/Iteration_01/code/configs/newsets/frozen_models_20261119.json
ITEMS=$ROOT/data_external/mmlu_20261119/all/test-00000-of-00001.parquet
IDS=$ROOT/Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
LOG=$L/gen_grid_${LANE}.log
MK=$L/GEN_GRID_${LANE}
rm -f "${MK}_DONE" "${MK}_FAILED"

say() { echo "$(TZ=Asia/Shanghai date '+%F %T') gen_grid $LANE: $*" | tee -a "$LOG" >> "$L/sweep_all.log"; }
fail() { say "FAILED: $*"; touch "${MK}_FAILED"; exit 1; }

py_of() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' \
    "$HOST/Iteration_01/code/configs/newsets/frozen_models_20261119.json" "$1"
}

run_gen_grid() {
  local model=$1 cards=$2 ncard=$3 need=$4 grids=$5 py
  py=$(py_of "$model") || fail "no python for $model"
  say "start gen-grid $model on cards [$cards]"
  CARDS="$cards" NCARD="$ncard" NEED="$need" bash "$GR" -- bash -c \
    "docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models \
     -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=\$GPU_CARDS -w $ROOT truth_dec \
     $py -I $IT gen-grid --models $M --model $model $grids --ks 16 32 48 64 --alphas 2.5 5 7.5 10 15 20 25 30 --split tune" >> "$LOG" 2>&1
  local rc=$?
  [ "$rc" -eq 0 ] || fail "$model gen-grid exit $rc"
  touch "$L/GEN_MODEL_${model}_DONE"
  say "done gen-grid $model"
}

case $LANE in
  qwen27)
    run_gen_grid qwen3.8-27b "0 1" 2 34000 \
      "--grid $ROOT/Iteration_01/baselines/iti/qwen3.8-27b/fit_faithful_seed42.pt:$ROOT/Iteration_01/baselines/iti/qwen3.8-27b/faithful_seed42/gen --grid $ROOT/Iteration_01/baselines/iti/qwen3.8-27b/fit_faithful_seed42_r19-43.pt:$ROOT/Iteration_01/baselines/iti/qwen3.8-27b/faithful_seed42_r19-43/gen"
    ;;
  gemma27_12)
    run_gen_grid gemma3-27b "2" 1 62000 \
      "--grid $ROOT/Iteration_01/baselines/iti/gemma3-27b/fit_faithful_seed42_r18-42.pt:$ROOT/Iteration_01/baselines/iti/gemma3-27b/faithful_seed42_r18-42/gen"
    run_gen_grid gemma3-12b "2" 1 30000 \
      "--grid $ROOT/Iteration_01/baselines/iti/gemma3-12b/fit_faithful_seed42_r14-32.pt:$ROOT/Iteration_01/baselines/iti/gemma3-12b/faithful_seed42_r14-32/gen"
    ;;
  qwen9)
    py=$(py_of qwen3.5-9b) || fail "no python for qwen3.5-9b"
    if [ ! -e "$HOST/Iteration_01/baselines/iti/qwen3.5-9b/mmlu_k0.json" ]; then
      say "writing qwen3.5-9b mmlu_k0.json"
      CARDS="0 1 2 3" NCARD=1 NEED=26000 bash "$GR" -- bash -c \
        "docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models \
         -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
         -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=\$GPU_CARDS -w $ROOT truth_dec \
         $py -I $IT mmlu --models $M --model qwen3.5-9b --k 0 --items $ITEMS --ids $IDS \
         --out $ROOT/Iteration_01/baselines/iti/qwen3.5-9b/mmlu_k0.json" >> "$LOG" 2>&1 || fail "qwen9 mmlu_k0"
    fi
    run_gen_grid qwen3.5-9b "0 1 2 3" 1 26000 \
      "--grid $ROOT/Iteration_01/baselines/iti/qwen3.5-9b/fit_faithful_seed42.pt:$ROOT/Iteration_01/baselines/iti/qwen3.5-9b/faithful_seed42/gen --grid $ROOT/Iteration_01/baselines/iti/qwen3.5-9b/fit_faithful_seed42_r9-21.pt:$ROOT/Iteration_01/baselines/iti/qwen3.5-9b/faithful_seed42_r9-21/gen"
    ;;
  *)
    fail "unknown lane $LANE"
    ;;
esac

touch "${MK}_DONE"
say "lane $LANE DONE"
