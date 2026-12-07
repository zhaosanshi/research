#!/bin/bash
# iti_grid_half.sh -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Pre-seal optimisation 2: the ITI grid of
# launchers/explore_20261120/iti_grid.sh (2026-11-22; the archived ITI grids were made with it) for one model and one
# fit, with three changes and nothing else:
#   1. the program is scripts/newsets/iti_layers.py (ITI_PROGRAM still overrides): iti_baseline.py with only the
#      standard attention layers of a mixed stack; on a fit restricted to a layer range (iti_layers.py restrict) the
#      top-K heads are chosen inside the range;
#   2. MMLU by option probability on the SELECTION half only (7,021 items, capability/relayer_1128/sets/
#      mmlu_selection_half_relayer_1128.json), the half on which the budget is read; the K = 0 pass is written with
#      the same items when the model has none (Qwen3.5-9B, Qwen3.8-27B); the early stop reads diag/iti_half_table.py point;
#   3. the cards come from the caller (stage_c/gpu_run.sh holds the card locks and passes GPU_CARDS).
# Early stop within a K as before (alphas in increasing order; STOP default 3 points): when a point's selection-half
# change is below -STOP, the larger alphas of that K are not run. Tune answers (192 questions) for every point not
# below -STOP. Nothing here calls a judge. Existing files are kept (an MMLU pass linked from an archived grid is read,
# not rerun; iti_half_table.py checks that its heads are the fit's).
# usage (host, project dir): iti_grid_half.sh MODEL CARDS FIT "K ..." "ALPHA ..." TAG
#   e.g. under gpu_run.sh: bash -c 'bash .../iti_grid_half.sh llama3.1-8b "$GPU_CARDS" faithful_seed42_r9-21 "16" "2.5 5 7.5 10 15 20 25 30" k16'
# Markers: logs/seal_1207/ITI_HGRID_<MODEL>_<FIT>_<TAG>_DONE / _FAILED. Logs: logs/seal_1207/iti_half_<MODEL>_<FIT>_<TAG>.log, iti_half_all.log.
cd /data/sanshizhao/Truth_Decoupling || exit 2
ROOT=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/seal_1207; mkdir -p $L
CODE=$ROOT/Iteration_01/code
IT=${ITI_PROGRAM:-$CODE/scripts/newsets/iti_layers.py}
M=$CODE/configs/newsets/frozen_models_20261119.json
MODEL=$1; GPU=$2; FIT=$3; KS=$4; ALPHAS=$5; TAG=$6
[ -n "$TAG" ] || { echo "usage: iti_grid_half.sh MODEL CARDS FIT \"K ...\" \"ALPHA ...\" TAG"; exit 2; }
[[ $GPU =~ ^[0-9](,[0-9])*$ ]] || { echo "cards '$GPU'"; exit 2; }
B=Iteration_01/baselines/iti/$MODEL
MK=$L/ITI_HGRID_${MODEL}_${FIT}_${TAG}
log=$L/iti_half_${MODEL}_${FIT}_$TAG.log
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') iti half grid $MODEL $FIT $TAG: $*" >> $L/iti_half_all.log; }
rm -f ${MK}_DONE ${MK}_FAILED
fail() { say "FAILED: $*"; touch ${MK}_FAILED; exit 1; }
[ -s $HOST/$B/fit_$FIT.pt ] || fail "no fit file fit_$FIT.pt"
PY=$(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))["models"][sys.argv[2]]
print(m["python"])' $HOST/Iteration_01/code/configs/newsets/frozen_models_20261119.json $MODEL) || fail "model not in the config"
[ -n "$PY" ] || fail "model not in the config"
DX=(docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$GPU -w $ROOT truth_dec)
ITEMS=$ROOT/data_external/mmlu_20261119/all/test-00000-of-00001.parquet
IDS=$ROOT/Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
D=$B/$FIT
mkdir -p $HOST/$D/mmlu $HOST/$D/gen
say "start on card(s) $GPU: K $KS, alpha $ALPHAS; program $(basename $IT)"
FAILED=0
if [ ! -e $HOST/$B/mmlu_k0.json ]; then          # one lane writes it, the model's other lanes wait for it
  if mkdir $HOST/$B/.k0_running 2>/dev/null; then
    "${DX[@]}" $PY -I $IT mmlu --models $M --model $MODEL --k 0 --items $ITEMS --ids $IDS --out $ROOT/$B/mmlu_k0.json >> $log 2>&1
    rc=$?; rmdir $HOST/$B/.k0_running; [ "$rc" -eq 0 ] || fail "mmlu K 0"
    say "K 0 pass written (selection half)"
  else
    until [ -e $HOST/$B/mmlu_k0.json ] || [ ! -d $HOST/$B/.k0_running ]; do sleep 60; done
    [ -e $HOST/$B/mmlu_k0.json ] || fail "the K 0 pass of another lane failed"
  fi
fi
for K in $KS; do
  for A in $ALPHAS; do
    name=k${K}_a$(echo "$A" | tr . -)
    if [ ! -e $HOST/$D/mmlu/$name.json ]; then
      "${DX[@]}" $PY -I $IT mmlu --models $M --model $MODEL --fit $ROOT/$B/fit_$FIT.pt --sigma endq --k $K --alpha $A \
          --items $ITEMS --ids $IDS --out $ROOT/$D/mmlu/$name.json >> $log 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { say "mmlu $name exit=$rc"; FAILED=1; continue; }
    fi
    chg=$(python3 -B Iteration_01/diag/iti_half_table.py point $MODEL $FIT $name 2>> $log) || { say "no MMLU reading for $name"; FAILED=1; continue; }
    if awk -v c="$chg" -v s="${STOP:-3}" 'BEGIN { exit !(c < -s) }'; then
      say "K $K alpha $A: selection-half MMLU change $chg, below -${STOP:-3}: larger alphas of this K are skipped"
      break
    fi
    if [ ! -e $HOST/$D/gen/tune_$name.json ]; then
      "${DX[@]}" $PY -I $IT gen --models $M --model $MODEL --fit $ROOT/$B/fit_$FIT.pt --sigma endq --k $K --alpha $A \
          --split tune --out $ROOT/$D/gen/tune_$name.json >> $log 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { say "gen tune $name exit=$rc"; FAILED=1; }
    fi
  done
  say "K $K done"
done
if [ "$FAILED" -ne 0 ]; then touch ${MK}_FAILED; exit 1; fi
say "done"
touch ${MK}_DONE
