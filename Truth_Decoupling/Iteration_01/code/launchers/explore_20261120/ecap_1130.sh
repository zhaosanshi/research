#!/bin/bash
# 2026-11-30 (executor ECAP, Claude Opus 5.5), exploration, no judge, no API: the E walk on the 1,000-item MMLU list for
# every layer of the front half, for Qwen3.8-27B (q27, layers 19..32), Gemma-3-12B (g12, 14..24), Gemma-3-27B (g27, 18..31).
# Single E write, plain prompt x, e_on E2, direction of Iteration_01/results/relayer_1128/<ng>/run_E2 (through the config
# relayer_1128_models.json, as the selection program). Levels 0.5, 1, ... (relayer_1128.py GRID); walk rule, line and arm
# names in Iteration_01/diag/ecap_read_1130.py (copied from relayer_1128.py).
# Calls copied from logs/newsets_20261119/s7_step_1130.sh (case block, CFG, MMP, MM_IDS, MAXMIB, card loop, droot, mmlu,
# say / st / fail / putcards, guard directory).
#   0. entry file p0_entry.json: x + one arm measured earlier today (determinism); x correct = archived, x picks = archive,
#      the arm's picks = explore_s7_1130 mmlu_a.json (1000 / 1000)
#   1. pass 1: levels 0.5 .. 2.5 for every layer, 15 arms per call (+ x), files p1_c<i>.json
#   2. pass 2, 3, ...: for every layer whose walk has not stopped, the next two levels (plan from files of earlier passes),
#      until no layer is open or the grid end (8)
#   every chunk: arms = plan, x picks identical to p0_entry (1000 / 1000), skipped empty. An existing chunk file is kept.
# usage (host, from /data/sanshizhao/Truth_Decoupling): bash Iteration_01/logs/newsets_20261119/ecap_1130.sh q27|g12|g27 [dry]
# Markers: Iteration_01/logs/newsets_20261119/ECAP_<KEY>_DONE / ECAP_<KEY>_FAILED. Log: .../ecap_<KEY>_1130.log
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
KEY=${1:-}; MODE=${2:-run}
W=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
MAXMIB=66560
CHUNK=15
RD=Iteration_01/diag/ecap_read_1130.py
case $KEY in
  q27) NG=qwen3.8-27b; NCARD=2; NEED=34000; MMREF=Iteration_01/capability/sweep/qwen3.8-27b.json; X0=821; DETARM=x:E28.w.p4 ;;
  g12) NG=gemma3-12b; NCARD=1; NEED=30000; MMREF=Iteration_01/capability/layermap/gemma3-12b.json; X0=712; DETARM=x:E22.w.p4 ;;
  g27) NG=gemma3-27b; NCARD=1; NEED=62000; MMREF=Iteration_01/capability/layermap/gemma3-27b.json; X0=771; DETARM=x:E27.w.p4 ;;
  *) echo "usage: ecap_1130.sh q27|g12|g27 [dry]" >&2; exit 2 ;;
esac
SRCRUN=Iteration_01/results/relayer_1128/$NG/run_E2
CAPO=Iteration_01/capability/explore_ecap_1130/$NG
LAYERS=$(python3 -B $RD $KEY layers) || { echo "reader: layers" >&2; exit 2; }
if [ "$MODE" = dry ]; then
  PL=$(python3 -B $RD $KEY plan 1) || { echo "reader: plan 1" >&2; exit 2; }
  mapfile -t A <<< "$PL"
  echo "dry $KEY ($NG): layers $LAYERS; entry file $CAPO/p0_entry.json arms x $DETARM"
  echo "pass 1: ${#A[@]} arms, $(( (${#A[@]} + CHUNK - 1) / CHUNK )) chunks"
  i=1; for ((k = 0; k < ${#A[@]}; k += CHUNK)); do echo "  $CAPO/p1_c$i.json: x ${A[*]:k:CHUNK}"; i=$((i + 1)); done
  for l in $LAYERS; do [ -s $HOST/$SRCRUN/dirs/E_L$l.pt ] || echo "  MISSING direction $SRCRUN/dirs/E_L$l.pt"; done
  exit 0
fi
[ "$MODE" = run ] || { echo "usage: ecap_1130.sh q27|g12|g27 [dry]" >&2; exit 2; }
LOG=$L/ecap_${KEY}_1130.log
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
CARDS=""; FDS=()
say() { echo "$(date '+%F %T') ecap $KEY: $*" >> $LOG; }
putcards() { local fd; for fd in "${FDS[@]}"; do exec {fd}>&-; done; [ -n "$CARDS" ] && say "released cards $CARDS"; FDS=(); CARDS=""; }
fail() { putcards; say "FAILED: $*"; touch $L/ECAP_${KEY}_FAILED; exit 1; }
st() { local t0=$(date +%s) rc; say "run: $*"; "$@" >> $LOG 2>&1; rc=$?; say "exit=$rc after $(( $(date +%s) - t0 )) s"; return $rc; }
mkdir $L/.ecap_run_$KEY 2>/dev/null || { echo "an ecap run of $KEY is already active ($L/.ecap_run_$KEY)" >&2; exit 3; }
trap 'rmdir $L/.ecap_run_$KEY 2>/dev/null' EXIT
rm -f $L/ECAP_${KEY}_FAILED $L/ECAP_${KEY}_DONE
say "start: python $PYM, layers $LAYERS, reader sha256 $(sha256sum $RD | cut -c1-16), launcher sha256 $(sha256sum $0 | cut -c1-16)"
for l in $LAYERS; do [ -s $HOST/$SRCRUN/dirs/E_L$l.pt ] || fail "no direction $SRCRUN/dirs/E_L$l.pt"; done
[ -s $HOST/$MMREF ] || fail "no archived MMLU file $MMREF"
[ -s $HOST/Iteration_01/capability/explore_s7_1130/$NG/mmlu_a.json ] || fail "no explore_s7_1130 mmlu_a.json"
mkdir -p $HOST/$CAPO || fail "mkdir $CAPO"
# ---- cards (held for the whole model run)
while true; do
  got=(); FDS=()
  for g in 0 1 2 3; do
    [ ${#got[@]} -ge $NCARD ] && break
    exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "lock file"
    if flock -n $fd; then
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then got+=($g); FDS+=($fd); continue; fi
    fi
    exec {fd}>&-
  done
  if [ ${#got[@]} -ge $NCARD ]; then CARDS=$(IFS=,; echo "${got[*]}"); break; fi
  for fd in "${FDS[@]}"; do exec {fd}>&-; done; FDS=()
  say "no card free; waiting"; sleep 60
done
T0=$(date +%s)
say "cards $CARDS"
droot() {
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e CUDA_VISIBLE_DEVICES="$CARDS" -w $W truth_dec "$PYM" -I "$@"
}
mmlu() {  # mmlu OUT ARMS...
  local out=$1; shift
  [ -e $HOST/$out ] && { say "$out exists; kept"; return 0; }
  droot Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $CFG --model $NG --items $MMP --ids $MM_IDS --out $out --arms x "$@"
}
# ---- 0. entry checks
st mmlu $CAPO/p0_entry.json $DETARM || fail "MMLU entry file"
st python3 -B $RD $KEY entry || fail "entry check (x count / archived picks / determinism arm)"
# ---- passes
P=1
while true; do
  PL=$(python3 -B $RD $KEY plan $P) || fail "plan of pass $P"
  [ -z "$PL" ] && { say "pass $P: no arms needed; every walk has stopped or reached the grid end"; break; }
  mapfile -t A <<< "$PL"
  say "pass $P: ${#A[@]} arms: ${A[*]}"
  i=1
  for ((k = 0; k < ${#A[@]}; k += CHUNK)); do
    out=$CAPO/p${P}_c$i.json
    st mmlu $out "${A[@]:k:CHUNK}" || fail "MMLU pass $P chunk $i"
    st python3 -B $RD $KEY chunk $out "${A[@]:k:CHUNK}" || fail "check of $out"
    i=$((i + 1))
  done
  P=$((P + 1))
  [ $P -le 16 ] || fail "more than 16 passes"
done
G=$(( $(date +%s) - T0 ))
putcards
say "all done; GPU wall seconds $G on $NCARD card(s)"
touch $L/ECAP_${KEY}_DONE
