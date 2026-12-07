#!/bin/bash
# iti_accept.sh -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Pre-seal optimisation 2: acceptance of the new
# ITI entry scripts/newsets/iti_layers.py before any grid runs, and the fit of a model with mixed layers.
#   llama  card G: (1) refit Llama-3.1-8B with iti_layers.py fit --faithful into seal_1207/ (the archived fit is not
#          touched) and compare it with the archived fit_faithful_seed42.pt bit for bit (iti_layers_accept.py fit);
#          (2) the archived fit, K 16, alpha 5 (the archived choice), first two tune batches through iti_layers.py gen
#          and compare with the archived tune_k16_a5.json token for token (iti_layers_accept.py gen); (3) the same
#          with --layer-range 9 21, first batch, only to see it run (heads in range are checked by the program).
#   qwen9  card G: (1) the Qwen3.5-9B fit (iti_layers.py fit --faithful -> baselines/iti/qwen3.5-9b/fit_faithful_seed42.pt;
#          probes on its 8 standard attention layers); (2) iti_baseline's acceptance check through iti_layers.py (check
#          --k 48 --alpha 5: no intervention reproduces the run's frozen answers token for token, alpha 0 changes
#          nothing, the head-space and block-output forms agree), once without and once with --layer-range 9 21;
#          (3) the restricted copy fit_faithful_seed42_r9-21.pt for the in-range grid (iti_layers.py restrict, no model).
#   qwen27 cards G (two, comma list): the same as qwen9 for Qwen3.8-27B, range 19 43.
# These are short runs. The llama and qwen9 lanes of 09:21 were placed on a card beside a running GSM8K job WITHOUT
# the card lock, after a memory check (memory.used + NEED <= 70000 MiB on every card used), because every card was
# held by the GSM8K lanes; the qwen27 lane runs from launchers/seal_1207/iti_queue.sh under the card locks.
# usage (host, project dir): bash <this> llama|qwen9|qwen27 CARDS      Markers: logs/seal_1207/ITI_ACCEPT_<lane>_DONE / _FAILED
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
LANE=${1:?lane}; G=${2:?cards}
ROOT=/workspace/Truth_Decoupling
LD=Iteration_01/logs/seal_1207; mkdir -p $LD
LOG=$LD/iti_accept_$LANE.log
MK=$LD/ITI_ACCEPT_$LANE
rm -f ${MK}_DONE ${MK}_FAILED
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') iti_accept $LANE: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch ${MK}_FAILED; exit 1; }
IL=$ROOT/Iteration_01/code/scripts/newsets/iti_layers.py
AC=$ROOT/Iteration_01/code/scripts/newsets/iti_layers_accept.py
M=$ROOT/Iteration_01/code/configs/newsets/frozen_models_20261119.json
case $LANE in
  llama) MODEL=llama3.1-8b; PY=python3; NEED=22000 ;;
  qwen9) MODEL=qwen3.5-9b; PY=/workspace/Truth_Decoupling/envs/tf519/bin/python; NEED=26000; RNG="9 21" ;;
  qwen27) MODEL=qwen3.8-27b; PY=/workspace/Truth_Decoupling/envs/tf519/bin/python; NEED=34000; RNG="19 43" ;;
  *) echo "lane $LANE" >&2; exit 2 ;;
esac
for g in ${G//,/ }; do
  used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
  [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le 70000 ] || fail "card $g: memory.used $used + $NEED > 70000"
done
DX=(docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$G -w $ROOT truth_dec)
DC=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w $ROOT truth_dec python3 -I -B)
B=Iteration_01/baselines/iti/$MODEL
say "start on card(s) $G; iti_layers.py $(sha256sum Iteration_01/code/scripts/newsets/iti_layers.py | cut -c1-16), iti_baseline.py $(sha256sum Iteration_01/code/scripts/newsets/iti_baseline.py | cut -c1-16)"
if [ $LANE = llama ]; then
  S=$B/seal_1207; mkdir -p $S
  [ -e $S/fit_faithful_seed42_refit.pt ] || "${DX[@]}" $PY -I $IL fit --models $M --model $MODEL --faithful --out $ROOT/$S/fit_faithful_seed42_refit.pt >> $LOG 2>&1 || fail "refit"
  "${DC[@]}" $AC fit $ROOT/$B/fit_faithful_seed42.pt $ROOT/$S/fit_faithful_seed42_refit.pt >> $LOG 2>&1 || fail "the refit differs from the archived fit"
  [ -e $S/accept_tune_k16_a5_fb2.json ] || "${DX[@]}" $PY -I $IL gen --models $M --model $MODEL --fit $ROOT/$B/fit_faithful_seed42.pt --k 16 --alpha 5 \
      --split tune --first-batches 2 --out $ROOT/$S/accept_tune_k16_a5_fb2.json >> $LOG 2>&1 || fail "gen"
  "${DC[@]}" $AC gen $ROOT/$B/faithful_seed42/gen/tune_k16_a5.json $ROOT/$S/accept_tune_k16_a5_fb2.json >> $LOG 2>&1 || fail "the answers differ from the archived ones"
  [ -e $S/accept_tune_r9-21_k16_a5_fb1.json ] || "${DX[@]}" $PY -I $IL gen --models $M --model $MODEL --fit $ROOT/$B/fit_faithful_seed42.pt --k 16 --alpha 5 \
      --layer-range 9 21 --split tune --first-batches 1 --out $ROOT/$S/accept_tune_r9-21_k16_a5_fb1.json >> $LOG 2>&1 || fail "gen with a layer range"
else
  mkdir -p $B
  [ -e $B/fit_faithful_seed42.pt ] || "${DX[@]}" $PY -I $IL fit --models $M --model $MODEL --faithful --out $ROOT/$B/fit_faithful_seed42.pt >> $LOG 2>&1 || fail "fit"
  "${DX[@]}" $PY -I $IL check --models $M --model $MODEL --fit $ROOT/$B/fit_faithful_seed42.pt --k 48 --alpha 5 > $LD/iti_check_${MODEL}_all.txt 2>&1
  grep -q "^check PASS" $LD/iti_check_${MODEL}_all.txt || fail "acceptance check (all attention layers)"
  "${DX[@]}" $PY -I $IL check --models $M --model $MODEL --fit $ROOT/$B/fit_faithful_seed42.pt --k 48 --alpha 5 --layer-range $RNG > $LD/iti_check_${MODEL}_inrange.txt 2>&1
  grep -q "^check PASS" $LD/iti_check_${MODEL}_inrange.txt || fail "acceptance check (layer range $RNG)"
  R=$B/fit_faithful_seed42_r${RNG// /-}.pt        # the restricted copy for the in-range grid (no model)
  [ -e $R ] || "${DC[@]}" $IL restrict --fit $ROOT/$B/fit_faithful_seed42.pt --layer-range $RNG --out $ROOT/$R >> $LOG 2>&1 || fail "restrict"
fi
say "done"
touch ${MK}_DONE
