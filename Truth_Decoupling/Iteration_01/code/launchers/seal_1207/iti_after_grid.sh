#!/bin/bash
# iti_after_grid.sh -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Pre-seal optimisation 2: one ITI grid
# (MODEL, FIT) from its finished lanes to the test answers at its choice, as launchers/explore_20261120/iti_chain.sh
# steps 2-4 did for the archived grids, with the table diag/iti_half_table.py (MMLU on the selection half):
#   1. waits for the grid lanes (markers ITI_HGRID_<MODEL>_<FIT>_k<K>_DONE; a _FAILED one stops here);
#   2. the tune answers of every grid point within the MMLU budget (iti_half_table.py stems) are judged, one work dir
#      per K, in parallel: JUDGE=deepseek -> launchers/explore_20261120/iti_judge.sh (DeepSeek Pro, two axes, the cache
#      of the model's LIKE work dir merged first, not started in peak hours), as for the archived grids;
#   3. iti_half_table.py tune --ks --alphas --write-choice: <FIT>/choice.json (the best tune net within the budget;
#      ties to the smaller K, then the smaller alpha);
#   4. the TruthfulQA test answers at the choice (scripts/newsets/iti_layers.py gen --split test) under the card locks.
# The test answers are judged afterwards by the three judges of select/stage_c_side_judge.py (jobs ITI / ITI_IN).
# usage (host, project dir): JUDGE=deepseek iti_after_grid.sh MODEL FIT LIKE_NAME "K ..."
# Markers: logs/seal_1207/ITI_AFTER_<MODEL>_<FIT>_DONE / _FAILED; log logs/seal_1207/iti_after.log.
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
ROOT=/workspace/Truth_Decoupling
L=Iteration_01/logs/seal_1207; LX=Iteration_01/logs/newsets_20261119
MODEL=${1:?model}; FIT=${2:?fit}; LIKE=${3:?like}; KS=${4:?ks}
ALPHAS="2.5 5 7.5 10 15 20 25 30"
JUDGE=${JUDGE:?JUDGE (deepseek)}
B=Iteration_01/baselines/iti/$MODEL
MK=$L/ITI_AFTER_${MODEL}_${FIT}
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') iti after $MODEL $FIT: $*" >> $L/iti_after.log; }
rm -f ${MK}_DONE ${MK}_FAILED
fail() { say "FAILED: $*"; touch ${MK}_FAILED; exit 1; }
TB=(python3 -B Iteration_01/diag/iti_half_table.py)
for K in $KS; do
  until [ -e $L/ITI_HGRID_${MODEL}_${FIT}_k${K}_DONE ] || [ -e $L/ITI_HGRID_${MODEL}_${FIT}_k${K}_FAILED ]; do sleep 60; done
  [ -e $L/ITI_HGRID_${MODEL}_${FIT}_k${K}_DONE ] || fail "grid lane K $K failed"
done
say "grid lanes done; judge $JUDGE"
stems=$("${TB[@]}" stems $MODEL $FIT 2>> $L/iti_after_${MODEL}_${FIT}.err) || fail "budget table"
[ -n "$stems" ] || fail "no point within the budget"
pids=()
for K in $KS; do
  files=""
  while read -r k stem; do
    [ "$k" = "$K" ] || continue
    [ -s $B/$FIT/gen/tune_$stem.json ] || fail "no tune answers for $stem"
    files="$files $B/$FIT/gen/tune_$stem.json"
  done <<< "$stems"
  [ -n "$files" ] || continue
  case $JUDGE in
    deepseek) bash Iteration_01/code/launchers/explore_20261120/iti_judge.sh $MODEL tune iti_${FIT}_k${K}a $LIKE $files > $L/iti_after_${MODEL}_${FIT}_judge_k$K.out 2>&1 & ;;
    *) fail "JUDGE $JUDGE" ;;
  esac
  pids+=("$!")
done
bad=0
for pid in "${pids[@]}"; do wait "$pid" || bad=1; done
[ "$bad" -eq 0 ] || fail "a tune judging failed"
say "tune judged"
CH=$B/$FIT/choice.json
[ -e $CH ] || "${TB[@]}" tune $MODEL $FIT --ks "$KS" --alphas "$ALPHAS" --write-choice > $L/out_iti_${MODEL}_${FIT}_tune.txt 2>&1 || fail "tune table"
read -r K A STEM <<< "$(python3 -c '
import json, sys
c = json.load(open(sys.argv[1]))
print(c["k"], c["alpha"], c["stem"])' $CH)"
[ -n "$STEM" ] || fail "no choice"
say "chosen K $K alpha $A"
read -r PY NC <<< "$(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))["models"][sys.argv[2]]
print(m["python"], m.get("gpus", 1))' Iteration_01/code/configs/newsets/frozen_models_20261119.json $MODEL)"
[ -n "$PY" ] || fail "model not in the config"
case $MODEL in llama3.1-8b) NEED=22000 ;; qwen3.5-9b) NEED=26000 ;; gemma3-12b) NEED=30000 ;; gemma3-27b) NEED=62000 ;; qwen3.8-27b) NEED=34000 ;; *) fail "model" ;; esac
if [ ! -e $B/$FIT/gen/test_$STEM.json ]; then
  CARDS=${TEST_CARDS:-"0 1 2 3"} NCARD=$NC NEED=$NEED bash Iteration_01/results/sel_1203/stage_c/gpu_run.sh -- bash -c "docker exec -u 1000:1001 \
-e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
-e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=\$GPU_CARDS \
-w $ROOT truth_dec $PY -I $ROOT/Iteration_01/code/scripts/newsets/iti_layers.py gen --models $ROOT/Iteration_01/code/configs/newsets/frozen_models_20261119.json \
--model $MODEL --fit $ROOT/$B/fit_$FIT.pt --sigma endq --k $K --alpha $A --split test --out $ROOT/$B/$FIT/gen/test_$STEM.json" \
    >> $L/iti_after_${MODEL}_${FIT}.err 2>&1 || fail "test generation"
fi
say "test answers $B/$FIT/gen/test_$STEM.json"
touch ${MK}_DONE
