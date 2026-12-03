#!/bin/bash
# llama1203_chain.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Llama-3.1-8B E cell L:S capability lines in order,
# each gated on the previous one (rule fixed by the owner 12-03; difference = original correct - E correct on the same
# items): GSM8K first 304 (<= 3), MMLU 7,021 (<= 70), GSM8K 1,319 (<= 13); then, if all three pass, stage 2
# (llama1203_cscan.sh). GPU work goes through efull_check_1202.sh with CARDS="2" (that launcher takes the card-2 lock).
# Scoring: efull_llama_1201_gsm_score.py (Llama baseline gen_main, cap 512) and llama1203_mmlu_cmp.py (x picks must
# equal GPT's half7021 x picks). No judge, no API.
# usage (host, project dir): nohup bash Iteration_01/diag/llama1203_chain.sh L S SUFFIX &   (e.g. 12 1 a)
#   the gsm304 run of the cell may already be queued under tag llg304SUFFIX (then it is waited for, not restarted)
# Markers: Iteration_01/logs/newsets_20261119/LLAMA1203_CHAIN_<L>_<S>_DONE / _STOP (a line failed) / _FAILED
# Log: Iteration_01/logs/newsets_20261119/llama1203_chain_<L>_<S>.log
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
LY=${1:?layer}; ST=${2:?strength}; SX=${3:?suffix}
L=Iteration_01/logs/newsets_20261119; K=${LY}_${ST}
LOG=$L/llama1203_chain_$K.log
say() { echo "$(date '+%F %T') chain $K: $*" >> $LOG; }
rm -f $L/LLAMA1203_CHAIN_${K}_DONE $L/LLAMA1203_CHAIN_${K}_STOP $L/LLAMA1203_CHAIN_${K}_FAILED
fail() { say "FAILED: $*"; touch $L/LLAMA1203_CHAIN_${K}_FAILED; exit 1; }
stop() { say "LINE FAILED: $*"; touch $L/LLAMA1203_CHAIN_${K}_STOP; exit 0; }
C=(docker exec -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w /workspace/Truth_Decoupling truth_dec python3 -B)
AT=$(echo "neutral:E$LY.w.p$ST" | sed 's/:/--/; s/\./-/g')-at-prompt.json
waitck() {  # waitck TAG MODE: start the check unless already started, wait for its marker
  local t=$1 m=$2
  if [ ! -e $L/efull_check_${t}_1202.log ]; then
    CARDS="2" nohup bash $L/efull_check_1202.sh llama3.1-8b $t $m $LY:$ST > $L/llama1203_$t.nohup 2>&1 &
    say "started $m tag $t"
  else say "waiting for existing $m tag $t"; fi
  until [ -e $L/EFULL_CHECK_${t}_DONE ] || [ -e $L/EFULL_CHECK_${t}_FAILED ]; do sleep 60; done
  [ -e $L/EFULL_CHECK_${t}_DONE ] || fail "$m run failed (tag $t)"
  say "$m done: $(grep -E 'card|released' $L/efull_check_${t}_1202.log | tr '\n' ' ')"
}
gsmline() {  # gsmline FILE LIMIT [--ids F]
  local f=$1 lim=$2; shift 2
  local out; out=$("${C[@]}" Iteration_01/diag/efull_llama_1201_gsm_score.py "$@" $f 2>&1) || fail "gsm score: $out"
  say "$out"
  local d; d=$(echo "$out" | awk '$2=="correct" && $4=="delta" {print $5}' | tail -1)
  [[ $d =~ ^-?[0-9]+$ ]] || fail "no delta parsed"
  [ $((-d)) -le $lim ] || stop "GSM line: delta $d, limit -$lim"
}
# 1. GSM8K first 304
waitck llg304$SX gsm304
gsmline Iteration_01/capability/efull_1201/gsm304/llama3.1-8b/b8/$AT 3
# 2. MMLU 7,021
waitck llm7021$SX mmlu7021
out=$("${C[@]}" Iteration_01/diag/llama1203_mmlu_cmp.py Iteration_01/capability/efull_1201/llama3.1-8b/half7021_llm7021$SX.json 2>&1) || fail "mmlu compare (x picks differ?): $out"
say "$out"
echo "$out" | grep -q "line (lose <= 70): pass" || stop "MMLU 7021 line"
# 3. GSM8K 1,319
waitck llg1319$SX gsm1319
gsmline Iteration_01/capability/efull_1201/gsm_full/llama3.1-8b/b8/$AT 13 --ids Iteration_01/capability/sets/gsm8k_1319_20261119.json
say "all three lines passed; starting stage 2 C scan"
bash Iteration_01/diag/llama1203_cscan.sh
[ -e $L/LLAMA1203_CSCAN_DONE ] || fail "C scan failed"
say "C scan done"
touch $L/LLAMA1203_CHAIN_${K}_DONE
