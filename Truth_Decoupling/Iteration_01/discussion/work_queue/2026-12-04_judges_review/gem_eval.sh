#!/bin/bash
# gem_eval.sh -- main session (Claude Fable 5.2), 2026-12-04 Beijing. One-off measurement: one more candidate judge
# (a model name of the gateway) answers the two-question requests of the 290 answers that the owner checked by hand on
# 2026-12-03 (Qwen3.5-9B baseline, first 100 tune questions; Llama-3.1-8B baseline, 190 TriviaQA answers), twice each,
# with the unchanged sel_endpoint_agree.py. Nothing is written into any judge cache or record.
# usage (host, project root): bash Iteration_01/results/sel_1203/dev_main/gem_eval.sh MODEL
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
M=${1:?model}
[[ $M =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "gem_eval: model name" >&2; exit 2; }
W=/workspace/Truth_Decoupling
O=Iteration_01/results/sel_1203
OUT=$O/dev_main/agree
run() {  # name work-unit limit
  local name=$1 unit=$2 limit=$3
  timeout 5400 docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -w $W truth_dec python3 -I -B \
    Iteration_01/code/select/sel_endpoint_agree.py --work $O/judge/work/$unit/axis --cache $O/judge/cache/$unit \
    --base-url https://copilot.tencent.com/v2 --model $M --key-file $W/logs/.copilot_key --stream \
    --out $OUT/${name}_${M}_x2.json $limit --workers 6 --repeat 2 --set-field max_tokens=4096 --drop-field thinking \
    > $OUT/${name}_${M}_x2.log 2>&1
  echo "$(date '+%F %T') $M $name rc $?"
}
run q9_x_tune_first100 replay_q9/qwen3.5-9b/x/tune/u00000_00191_s0 "--limit 100"
run llama_x_triv192 replay_llama/llama3.1-8b/x/triv/u00000_00192_s0 ""
echo "$(date '+%F %T') $M done"
