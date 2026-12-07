#!/bin/bash
# iti_queue.sh -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Pre-seal optimisation 2: GPU jobs of the ITI
# grids and of the two in-range CAA test generations, run by workers that each own a card (or a card pair) and take
# jobs from a queue directory in name order (claim = mkdir <job>.claim; result <job>.done / <job>.failed).
# Every job runs under stage_c/gpu_run.sh (the usual card locks; NEED per model below), so it never shares a card
# with a GSM8K lane or another job.
# Job files (one line each):
#   grid MODEL FIT K        launchers/seal_1207/iti_grid_half.sh MODEL <cards> FIT "K" "2.5 5 7.5 10 15 20 25 30" kK
#   caa MODEL LAYER MULT    the TruthfulQA test answers of CAA at LAYER x MULT, exactly as launchers/explore_20261120/
#                           caa_chain.sh step 6 made the archived ones (scripts/review_checks/e44_positions.py gen
#                           generate in the CAA run dir Iteration_01/baselines/caa/MODEL/run_caa, arm x:E<L>.md.p<M>)
#   accept MODEL            launchers/seal_1207/iti_accept.sh qwen27 <cards> (fit and acceptance checks of Qwen3.8-27B)
# usage (host, project dir):
#   iti_queue.sh worker QUEUE CARDS NCARD [MARKER ...]   waits until every MARKER_DONE or MARKER_FAILED exists, then
#                                                        works through QUEUE (a directory of *.job files) and exits
#   iti_queue.sh job QUEUE CARDS NCARD JOBFILE            run one job (what a worker does per file)
# Log: logs/seal_1207/iti_queue.log; worker markers logs/seal_1207/ITI_WORKER_<queue>_<cards>_DONE.
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
ROOT=/workspace/Truth_Decoupling
L=Iteration_01/logs/seal_1207; mkdir -p $L
S=Iteration_01/code/launchers/seal_1207
GR=Iteration_01/results/sel_1203/stage_c/gpu_run.sh
ALPHAS="2.5 5 7.5 10 15 20 25 30"
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') iti_queue $*" >> $L/iti_queue.log; }
need_of() { case $1 in llama3.1-8b) echo 22000 ;; qwen3.5-9b) echo 26000 ;; gemma3-12b) echo 30000 ;; gemma3-27b) echo 62000 ;; qwen3.8-27b) echo 34000 ;; *) return 1 ;; esac; }

run_job() {   # run_job CARDS NCARD JOBFILE
  local cards=$1 ncard=$2 f=$3 kind model a b c need
  read -r kind model a b c < "$f"
  need=$(need_of "$model") || { say "job $f: unknown model $model"; return 2; }
  case $kind in
    grid)
      CARDS="$cards" NCARD=$ncard NEED=$need bash $GR -- bash -c "bash $S/iti_grid_half.sh $model \"\$GPU_CARDS\" $a \"$b\" \"$ALPHAS\" k$b" ;;
    caa)
      local B=Iteration_01/baselines/caa/$model CODE PY SRC E_ON
      read -r CODE PY SRC E_ON < <(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))["models"][sys.argv[2]]
print(m["code"], m["python"], m["source_run"], m["e_on"])' $B/models_run_caa.json "$model") || return 2
      [ -n "$E_ON" ] || return 2
      local tokf="x--E$a-md-p${b//./-}-at-gen_test.json"
      [ -e $B/run_caa/eval_extra/gen/$tokf ] && { say "job $f: $tokf exists"; return 0; }
      CARDS="$cards" NCARD=$ncard NEED=$need bash $GR -- bash -c "docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache \
-e TD_MODEL_ROOT=$ROOT/models -e TD_DATA_DIR=$ROOT/code/data/processed -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
-e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=\$GPU_CARDS -e PYTHONPATH=$ROOT/$CODE \
-w $ROOT/$CODE truth_dec $PY scripts/review_checks/e44_positions.py gen generate --source-run $ROOT/$SRC --run-dir $ROOT/$B/run_caa \
--e-on $E_ON --split test --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42 --arms x:E$a.md.p$b" >> $L/caa_inrange_$model.log 2>&1
      local rc=$?
      [ $rc -eq 0 ] && [ -e $B/run_caa/eval_extra/gen/$tokf ] || { say "job $f: caa rc $rc"; return 1; } ;;
    accept)
      CARDS="$cards" NCARD=$ncard NEED=$need bash $GR -- bash -c "bash $S/iti_accept.sh qwen27 \"\$GPU_CARDS\"" ;;
    *) say "job $f: kind $kind"; return 2 ;;
  esac
}

case ${1:-} in
  job) run_job "$3" "$4" "$5"; exit $? ;;
  worker) ;;
  *) echo "usage: iti_queue.sh worker QUEUE CARDS NCARD [MARKER ...] | job QUEUE CARDS NCARD JOBFILE" >&2; exit 2 ;;
esac
Q=$2; CARDS=$3; NCARD=$4; shift 4
[ -d "$Q" ] || { echo "no queue $Q" >&2; exit 2; }
WN=$(basename $Q)_${CARDS// /-}
for mk in "$@"; do
  say "worker $WN waits for $mk"
  until [ -e ${mk}_DONE ] || [ -e ${mk}_FAILED ]; do sleep 60; done
done
say "worker $WN starts"
while :; do
  got=""
  for f in $(ls $Q/*.job 2>/dev/null | sort); do
    mkdir $f.claim 2>/dev/null && { got=$f; break; }
  done
  [ -n "$got" ] || break
  say "worker $WN: $(basename $got) ($(cat $got))"
  if run_job "$CARDS" "$NCARD" "$got"; then touch $got.done; say "worker $WN: $(basename $got) done"
  else touch $got.failed; say "worker $WN: $(basename $got) FAILED"; fi
done
say "worker $WN: queue empty"
touch $L/ITI_WORKER_${WN}_DONE
